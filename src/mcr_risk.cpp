// mcr_risk: a risk run from a job file, in one process or split into shards.
//
//   mcr_risk single JOB [--threads T] [--memory bounded|full|automatic] [--gpu D]
//   mcr_risk run JOB --shards K [--jobs J] [--threads T] [--retries R] [--gpu LIST]
//                    [--timeout SECONDS] [--dir DIR] [--keep] [--fail I:MODE[:TIMES]]...
//   mcr_risk shard JOB --shard I/K --out FILE [--threads T] [--widen LIST] [--gpu D]
//   mcr_risk merge JOB FILE... [--widen LIST]
//
// The job format is described in mcr/risk_io.hpp. Every form prints the same
// report, with the same bits: `run` starts K worker processes (`shard`), J at a
// time, retries any that crash, time out or return a bad file, and merges
// their results in chunk order. `shard` and `merge` do the same by hand, for
// shards run on other machines (same build, see risk_fingerprint): run shard
// I/K for every I, collect the files, merge.
//
// If a pivot or bracket misses (essentially never), `run` widens the plan and
// runs every shard again; `merge` prints the confidences to pass as --widen to
// a second round of `shard`. --fail makes shard I fail on its first TIMES
// attempts (default 1), for testing: MODE is crash (exit 70, no file), hang
// (never finish; needs --timeout), truncate or corrupt (a bad file).
//
// --gpu (in a build with -DMCR_CUDA=ON) simulates on CUDA device D, with the
// same bits; the plan and the merge stay on the CPU. `run --gpu 0,1` gives
// shard I device I mod 2, so several GPUs share a run.
//
// Exit status: 0 report printed, 1 failed, 2 bad usage or job, 3 merge missed.

#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "mcr/risk.hpp"
#include "mcr/risk_io.hpp"
#include "mcr/thread_pool.hpp"
#if defined(MCR_HAVE_CUDA)
#include "mcr/cuda.hpp"
#endif

extern char** environ;

namespace {

struct Usage : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Args {
  std::string command;
  std::string job_path;
  std::vector<std::string> files;
  std::map<std::string, std::vector<std::string>> options;

  [[nodiscard]] bool has(const std::string& k) const { return options.count(k) != 0; }
  [[nodiscard]] std::string get(const std::string& k, const std::string& fallback = "") const {
    const auto it = options.find(k);
    return it == options.end() ? fallback : it->second.back();
  }
  [[nodiscard]] std::uint64_t number(const std::string& k, std::uint64_t fallback) const {
    if (!has(k)) return fallback;
    const std::string v = get(k);
    if (v.empty() || v.find_first_not_of("0123456789") != std::string::npos)
      throw Usage("--" + k + " needs a whole number");
    return std::stoull(v);
  }
};

Args parse_args(int argc, char** argv) {
  if (argc < 3) throw Usage("need a command and a job file");
  Args a;
  a.command = argv[1];
  a.job_path = argv[2];
  for (int i = 3; i < argc; ++i) {
    const std::string w = argv[i];
    if (w.rfind("--", 0) == 0) {
      const std::string k = w.substr(2);
      if (k == "keep") {
        a.options[k].push_back("1");
      } else {
        if (i + 1 >= argc) throw Usage(w + " needs a value");
        a.options[k].push_back(argv[++i]);
      }
    } else {
      a.files.push_back(w);
    }
  }
  return a;
}

mcr::RiskJob load_job(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw Usage("cannot read job file " + path);
  return mcr::read_job(in);
}

std::vector<std::size_t> parse_list(const std::string& s) {
  std::vector<std::size_t> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ','))
    if (!item.empty()) out.push_back(static_cast<std::size_t>(std::stoull(item)));
  return out;
}

std::string join(const std::vector<std::size_t>& v) {
  std::string s;
  for (std::size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
  return s;
}

std::unique_ptr<mcr::ThreadPool> make_pool(std::uint64_t threads) {
  if (threads <= 1) return nullptr;
  return std::make_unique<mcr::ThreadPool>(static_cast<std::size_t>(threads));
}

std::uint64_t hardware_threads() {
  const unsigned n = std::thread::hardware_concurrency();
  return n == 0 ? 1 : n;
}

// Exact (hex) and readable forms of every number in the report.
void print_report(const mcr::RiskReport& r) {
  auto both = [](const char* name, double v) { std::printf("%s %a %.17g\n", name, v, v); };
  std::printf("pnl.count %" PRIu64 "\n", r.pnl.count());
  both("pnl.mean", r.pnl.mean());
  both("pnl.variance", r.pnl.variance());
  both("mean_std_error", r.mean_std_error);
  for (const mcr::TailRisk& t : r.tails) {
    std::printf("tail %.17g size %" PRIu64 "\n", t.confidence, t.tail_size);
    both("  var", t.var);
    both("  cvar", t.cvar);
  }
  std::printf("shift_components %zu\n", r.shift_components);
  std::printf("tail_values_kept %" PRIu64 "\n", r.tail_values_kept);
}

struct Run {
  mcr::RiskJob job;
  mcr::CorrelatedGbm model;
  mcr::Portfolio pf;
  mcr::RiskPlan plan;
  std::uint64_t fingerprint;
};

Run plan_run(const mcr::RiskJob& job, mcr::ThreadPool* pool,
             const std::vector<std::size_t>& widen) {
  Run run{job, job.model(), job.portfolio(), {}, 0};
  run.plan = mcr::plan_risk(run.model, run.pf, job.paths, job.seed, job.confidences, pool,
                            job.risk_options());
  mcr::widen_plan(run.plan, widen);
  run.fingerprint = mcr::risk_fingerprint(job, run.plan);
  return run;
}

std::pair<std::uint64_t, std::uint64_t> parse_shard(const std::string& s) {
  const auto slash = s.find('/');
  if (slash == std::string::npos) throw Usage("--shard takes I/K");
  const std::string i = s.substr(0, slash), k = s.substr(slash + 1);
  if (i.empty() || k.empty() || i.find_first_not_of("0123456789") != std::string::npos ||
      k.find_first_not_of("0123456789") != std::string::npos)
    throw Usage("--shard takes I/K");
  return {std::stoull(i), std::stoull(k)};
}

// The CUDA device of --gpu, if given.
std::optional<int> gpu_device(const Args& a) {
  if (!a.has("gpu")) return std::nullopt;
#if defined(MCR_HAVE_CUDA)
  return static_cast<int>(a.number("gpu", 0));
#else
  throw Usage("--gpu needs a build with CUDA (cmake -DMCR_CUDA=ON)");
#endif
}

// ------------------------------------------------------------------ single

int cmd_single(const Args& a) {
  const mcr::RiskJob job = load_job(a.job_path);
  const auto pool = make_pool(a.number("threads", hardware_threads()));
  mcr::RiskOptions opt = job.risk_options();
  const std::string memory = a.get("memory", "bounded");
  if (memory == "bounded") opt.tail_memory = mcr::TailMemory::bounded;
  else if (memory == "full") opt.tail_memory = mcr::TailMemory::full;
  else if (memory == "automatic") opt.tail_memory = mcr::TailMemory::automatic;
  else throw Usage("--memory is bounded, full or automatic");
  if (const auto device = gpu_device(a)) {
#if defined(MCR_HAVE_CUDA)
    mcr::cuda::GpuOptions g;
    g.device = *device;
    print_report(mcr::cuda::simulate_risk(job.model(), job.portfolio(), job.paths, job.seed,
                                          job.confidences, pool.get(), opt, g));
    return 0;
#endif
  }
  print_report(mcr::simulate_risk(job.model(), job.portfolio(), job.paths, job.seed,
                                  job.confidences, pool.get(), opt));
  return 0;
}

// ------------------------------------------------------------------- shard

int cmd_shard(const Args& a) {
  const mcr::RiskJob job = load_job(a.job_path);
  if (!a.has("shard") || !a.has("out")) throw Usage("shard needs --shard I/K and --out FILE");
  const auto [i, k] = parse_shard(a.get("shard"));
  const auto device = gpu_device(a);
  const auto pool = make_pool(a.number("threads", hardware_threads()));
  const Run run = plan_run(job, pool.get(), parse_list(a.get("widen")));
  const std::string inject = a.get("inject");
  if (inject == "crash") std::_Exit(70);  // dies without a file (abort would leave crash reports)
  if (inject == "hang")
    for (;;) std::this_thread::sleep_for(std::chrono::seconds(1));

  const mcr::ChunkRange range = mcr::shard_chunks(run.plan, i, k);
  mcr::RiskShard shard;
#if defined(MCR_HAVE_CUDA)
  if (device) {
    mcr::cuda::GpuOptions g;
    g.device = *device;
    shard = mcr::cuda::run_risk_shard(run.model, run.pf, run.plan, range, g);
  }
#endif
  if (!device) shard = mcr::run_risk_shard(run.model, run.pf, run.plan, range, pool.get());
  std::ostringstream bytes;
  mcr::write_shard(bytes, run.fingerprint, shard);
  std::string data = std::move(bytes).str();
  if (inject == "truncate") data.resize(data.size() / 2);
  if (inject == "corrupt") data[data.size() / 2] = static_cast<char>(data[data.size() / 2] ^ 0x10);

  // Write then rename, so a reader never sees a half-written file under the
  // final name.
  const std::string out = a.get("out"), tmp = out + ".tmp";
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    f.write(data.data(), static_cast<std::streamsize>(data.size()));
    if (!f) throw std::runtime_error("cannot write " + tmp);
  }
  std::filesystem::rename(tmp, out);
  return 0;
}

// ------------------------------------------------------------------- merge

int report_or_missed(const Run& run, std::vector<mcr::RiskShard> shards,
                     std::vector<std::size_t>* missed_out) {
  mcr::RiskMerge merged = mcr::merge_risk_shards(run.plan, std::move(shards));
  if (!merged.missed.empty()) {
    if (missed_out != nullptr) *missed_out = merged.missed;
    return 3;
  }
  print_report(merged.report);
  return 0;
}

int cmd_merge(const Args& a) {
  const mcr::RiskJob job = load_job(a.job_path);
  if (a.files.empty()) throw Usage("merge needs shard files");
  const auto pool = make_pool(a.number("threads", hardware_threads()));
  const std::vector<std::size_t> widen = parse_list(a.get("widen"));
  const Run run = plan_run(job, pool.get(), widen);
  std::vector<mcr::RiskShard> shards;
  for (const std::string& f : a.files) {
    std::ifstream in(f, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + f);
    shards.push_back(mcr::read_shard(in, run.fingerprint));
  }
  std::vector<std::size_t> missed;
  const int status = report_or_missed(run, std::move(shards), &missed);
  if (status == 3) {
    std::vector<std::size_t> all = widen;
    all.insert(all.end(), missed.begin(), missed.end());
    std::fprintf(stderr,
                 "mcr_risk: the plan missed confidences %s; run every shard again with "
                 "--widen %s and merge with the same\n",
                 join(missed).c_str(), join(all).c_str());
  }
  return status;
}

// --------------------------------------------------------------------- run

struct Worker {
  pid_t pid;
  std::uint64_t shard;
  std::chrono::steady_clock::time_point start;
};

std::string describe(int status) {
  if (WIFEXITED(status)) return "exited with status " + std::to_string(WEXITSTATUS(status));
  if (WIFSIGNALED(status)) return std::string("killed by signal ") + std::to_string(WTERMSIG(status));
  return "stopped";
}

// Runs every shard of `run` as a worker process and returns the shards, or
// throws if one fails more than `retries` times.
std::vector<mcr::RiskShard> run_workers(const Args& a, const Run& run, const char* self,
                                        const std::string& dir, std::uint64_t k,
                                        const std::vector<std::size_t>& widen) {
  const std::uint64_t jobs = std::max<std::uint64_t>(1, a.number("jobs", std::min<std::uint64_t>(k, 4)));
  const std::uint64_t threads =
      a.number("threads", std::max<std::uint64_t>(1, hardware_threads() / jobs));
  const std::uint64_t retries = a.number("retries", 2);
  const double timeout = a.has("timeout") ? std::stod(a.get("timeout")) : 0.0;
  std::vector<std::size_t> gpus;  // --gpu LIST: shard i on device gpus[i % size]
  if (a.has("gpu")) {
#if !defined(MCR_HAVE_CUDA)
    throw Usage("--gpu needs a build with CUDA (cmake -DMCR_CUDA=ON)");
#endif
    gpus = parse_list(a.get("gpu"));
    if (gpus.empty()) throw Usage("--gpu needs device numbers");
  }

  // --fail I:MODE[:TIMES]
  std::map<std::uint64_t, std::pair<std::string, std::uint64_t>> faults;
  if (a.has("fail"))
    for (const std::string& f : a.options.at("fail")) {
      std::vector<std::string> parts;
      std::stringstream ss(f);
      for (std::string p; std::getline(ss, p, ':');) parts.push_back(p);
      if (parts.size() < 2 || parts.size() > 3) throw Usage("--fail takes I:MODE[:TIMES]");
      faults[std::stoull(parts[0])] = {parts[1], parts.size() == 3 ? std::stoull(parts[2]) : 1};
    }

  std::deque<std::uint64_t> pending;
  for (std::uint64_t i = 0; i < k; ++i) pending.push_back(i);
  std::vector<std::uint64_t> attempts(k, 0);
  std::vector<std::optional<mcr::RiskShard>> done(k);
  std::vector<Worker> running;
  std::uint64_t finished = 0;
  auto path_of = [&](std::uint64_t i) { return dir + "/shard-" + std::to_string(i) + ".bin"; };
  auto kill_all = [&] {
    for (const Worker& w : running) {
      kill(w.pid, SIGKILL);
      int st;
      waitpid(w.pid, &st, 0);
    }
  };

  while (finished < k) {
    while (running.size() < jobs && !pending.empty()) {
      const std::uint64_t i = pending.front();
      pending.pop_front();
      std::filesystem::remove(path_of(i));
      std::vector<std::string> argv_s = {self,      "shard",   a.job_path,
                                         "--shard", std::to_string(i) + "/" + std::to_string(k),
                                         "--out",   path_of(i),
                                         "--threads", std::to_string(threads)};
      if (!widen.empty()) argv_s.insert(argv_s.end(), {"--widen", join(widen)});
      if (!gpus.empty())
        argv_s.insert(argv_s.end(), {"--gpu", std::to_string(gpus[i % gpus.size()])});
      if (const auto f = faults.find(i); f != faults.end() && attempts[i] < f->second.second)
        argv_s.insert(argv_s.end(), {"--inject", f->second.first});
      std::vector<char*> argv_c;
      for (std::string& s : argv_s) argv_c.push_back(s.data());
      argv_c.push_back(nullptr);
      pid_t pid;
      const int err = std::strchr(self, '/') != nullptr
                          ? posix_spawn(&pid, self, nullptr, nullptr, argv_c.data(), environ)
                          : posix_spawnp(&pid, self, nullptr, nullptr, argv_c.data(), environ);
      if (err != 0) {
        kill_all();
        throw std::runtime_error(std::string("cannot start a worker: ") + std::strerror(err));
      }
      running.push_back({pid, i, std::chrono::steady_clock::now()});
    }

    bool progressed = false;
    for (std::size_t w = 0; w < running.size();) {
      const Worker worker = running[w];
      int status = 0;
      std::string failure;
      const pid_t r = waitpid(worker.pid, &status, WNOHANG);
      const double elapsed =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - worker.start).count();
      if (r == 0 && !(timeout > 0.0 && elapsed > timeout)) {
        ++w;
        continue;
      }
      if (r == 0) {
        kill(worker.pid, SIGKILL);
        waitpid(worker.pid, &status, 0);
        char buf[64];
        std::snprintf(buf, sizeof buf, "timed out after %g s", timeout);
        failure = buf;
      } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        failure = describe(status);
      } else {
        try {
          std::ifstream in(path_of(worker.shard), std::ios::binary);
          if (!in) throw std::runtime_error("no shard file");
          mcr::RiskShard s = mcr::read_shard(in, run.fingerprint);
          const mcr::ChunkRange want = mcr::shard_chunks(run.plan, worker.shard, k);
          if (s.chunks.first != want.first || s.chunks.last != want.last)
            throw std::runtime_error("shard file covers the wrong chunks");
          done[worker.shard] = std::move(s);
          ++finished;
        } catch (const std::exception& e) {
          failure = e.what();
        }
      }
      running.erase(running.begin() + static_cast<std::ptrdiff_t>(w));
      progressed = true;
      if (!failure.empty()) {
        ++attempts[worker.shard];
        std::fprintf(stderr, "mcr_risk: shard %" PRIu64 " attempt %" PRIu64 " failed: %s\n",
                     worker.shard, attempts[worker.shard], failure.c_str());
        if (attempts[worker.shard] > retries) {
          kill_all();
          throw std::runtime_error("shard " + std::to_string(worker.shard) + " failed " +
                                   std::to_string(attempts[worker.shard]) + " times");
        }
        pending.push_back(worker.shard);
      }
    }
    if (!progressed) std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }

  std::vector<mcr::RiskShard> shards;
  for (auto& s : done) shards.push_back(std::move(*s));
  return shards;
}

int cmd_run(const Args& a, const char* self) {
  const mcr::RiskJob job = load_job(a.job_path);
  if (!a.has("shards")) throw Usage("run needs --shards K");
  const std::uint64_t k = a.number("shards", 1);
  if (k == 0) throw Usage("--shards must be at least 1");

  std::string dir = a.get("dir");
  bool made_dir = false;
  if (dir.empty()) {
    const char* tmp = std::getenv("TMPDIR");
    std::string tmpl = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") +
                       "/mcr_risk.XXXXXX";
    if (mkdtemp(tmpl.data()) == nullptr) throw std::runtime_error("cannot make a work directory");
    dir = tmpl;
    made_dir = true;
  } else {
    std::filesystem::create_directories(dir);
  }

  const auto pool = make_pool(hardware_threads());
  std::vector<std::size_t> widen;
  int status = 1;
  for (int round = 0; round < 2; ++round) {
    const Run run = plan_run(job, pool.get(), widen);
    std::vector<std::size_t> missed;
    status = report_or_missed(run, run_workers(a, run, self, dir, k, widen), &missed);
    if (status != 3) break;
    std::fprintf(stderr, "mcr_risk: the plan missed confidences %s; widening and running again\n",
                 join(missed).c_str());
    widen.insert(widen.end(), missed.begin(), missed.end());
  }
  if (made_dir && !a.has("keep")) std::filesystem::remove_all(dir);
  return status == 3 ? 1 : status;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args a = parse_args(argc, argv);
    if (a.command == "single") return cmd_single(a);
    if (a.command == "shard") return cmd_shard(a);
    if (a.command == "merge") return cmd_merge(a);
    if (a.command == "run") return cmd_run(a, argv[0]);
    throw Usage("unknown command '" + a.command + "'");
  } catch (const Usage& e) {
    std::fprintf(stderr,
                 "mcr_risk: %s\n"
                 "usage: mcr_risk single JOB [--threads T] [--memory bounded|full|automatic]\n"
                 "                           [--gpu D]\n"
                 "       mcr_risk run JOB --shards K [--jobs J] [--threads T] [--retries R]\n"
                 "                        [--timeout S] [--dir DIR] [--keep] [--fail I:MODE[:N]]\n"
                 "                        [--gpu LIST]\n"
                 "       mcr_risk shard JOB --shard I/K --out FILE [--threads T] [--widen LIST]\n"
                 "                      [--gpu D]\n"
                 "       mcr_risk merge JOB FILE... [--widen LIST]\n",
                 e.what());
    return 2;
  } catch (const std::invalid_argument& e) {
    std::fprintf(stderr, "mcr_risk: %s\n", e.what());
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mcr_risk: %s\n", e.what());
    return 1;
  }
}
