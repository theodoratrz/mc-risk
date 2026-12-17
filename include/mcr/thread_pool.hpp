#pragma once
// A small fixed-size thread pool with one operation: parallel_for over task
// indices [0, n). The calling thread works too, so a pool of size T starts T - 1
// workers.
//
// Tasks are handed out dynamically (an atomic counter), so which thread runs
// which task varies from run to run. Determinism therefore does not come from
// here: callers write each task's result into its own slot and combine the slots
// in index order afterwards (see mcr/parallel.hpp).
//
// Two backends, chosen when the pool is made, with the same rules:
//   threads: the pool's own std::threads (the default, always available).
//   openmp:  an OpenMP parallel region per call, num_threads(size()) on the
//            region itself (never omp_set_num_threads, so pools of different
//            sizes do not affect each other), tasks handed out with
//            schedule(dynamic, 1). Needs a build with MCR_OPENMP (CMake option
//            MCR_OPENMP=ON); without it, asking for it throws.
// Neither backend reduces anything: callers write each task's result into its
// own slot and merge the slots in index order (mcr/parallel.hpp), so results
// are bit-identical across backends and thread counts.
//
// Rules:
// - parallel_for blocks until every task has finished.
// - If tasks throw, the remaining unstarted tasks are skipped and the first
//   exception caught is rethrown on the calling thread. The pool stays usable.
//   (OpenMP: exceptions cannot leave a parallel region, so each task's is
//   caught inside it, the first one kept, and rethrown after the region ends.)
// - Nested calls: a parallel_for issued from inside a task, on any pool of
//   either backend, runs all its tasks inline on the calling thread, in index
//   order, instead of deadlocking or oversubscribing.
// - Calls from different threads on the same pool are serialised.

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace mcr {

class ThreadPool {
 public:
  enum class Backend { threads, openmp };

  // Whether this build has the OpenMP backend.
  [[nodiscard]] static constexpr bool openmp_available() noexcept {
#ifdef MCR_OPENMP
    return true;
#else
    return false;
#endif
  }

  // Total threads including the caller; 0 means std::thread::hardware_concurrency().
  // Throws std::invalid_argument for Backend::openmp in a build without MCR_OPENMP.
  explicit ThreadPool(std::size_t n_threads = 0, Backend backend = Backend::threads)
      : backend_(backend) {
    if (n_threads == 0) n_threads = std::max<std::size_t>(1, std::thread::hardware_concurrency());
    size_ = n_threads;
    if (backend == Backend::openmp) {
      if (!openmp_available())
        throw std::invalid_argument(
            "ThreadPool: the OpenMP backend is not in this build; configure with "
            "-DMCR_OPENMP=ON");
      return;  // OpenMP keeps its own threads
    }
    workers_.reserve(n_threads - 1);
    try {
      for (std::size_t i = 0; i + 1 < n_threads; ++i) workers_.emplace_back([this] { worker_loop(); });
    } catch (...) {
      shutdown();
      throw;
    }
  }

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  ~ThreadPool() { shutdown(); }

  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] Backend backend() const noexcept { return backend_; }

  // Calls f(i) once for every i in [0, n_tasks).
  template <class F>
  void parallel_for(std::size_t n_tasks, F&& f) {
    if (n_tasks == 0) return;
    if (size_ == 1 || n_tasks == 1 || in_task_) {
      for (std::size_t i = 0; i < n_tasks; ++i) f(i);
      return;
    }
    if (backend_ == Backend::openmp) {
      run_openmp(n_tasks, f);
      return;
    }
    using Fn = std::remove_reference_t<F>;
    Job job;
    job.invoke = [](void* ctx, std::size_t i) { (*static_cast<Fn*>(ctx))(i); };
    job.ctx = const_cast<std::remove_const_t<Fn>*>(std::addressof(f));
    job.n_tasks = n_tasks;

    const std::lock_guard submit(submit_mutex_);
    {
      const std::lock_guard lk(mutex_);
      job_ = &job;
      busy_ = workers_.size();
      ++generation_;
    }
    work_cv_.notify_all();
    run(job);
    {
      std::unique_lock lk(mutex_);
      done_cv_.wait(lk, [this] { return busy_ == 0; });
      job_ = nullptr;
    }
    if (job.error) std::rethrow_exception(job.error);
  }

 private:
  template <class F>
  void run_openmp([[maybe_unused]] std::size_t n_tasks, [[maybe_unused]] F& f) {
#ifdef MCR_OPENMP
    const std::lock_guard submit(submit_mutex_);
    const auto n = static_cast<std::int64_t>(n_tasks);
    std::atomic<bool> failed{false};
    std::exception_ptr error;
#pragma omp parallel num_threads(static_cast<int>(size_))
    {
      in_task_ = true;
#pragma omp for schedule(dynamic, 1)
      for (std::int64_t i = 0; i < n; ++i) {
        if (failed.load(std::memory_order_relaxed)) continue;
        try {
          f(static_cast<std::size_t>(i));
        } catch (...) {
#pragma omp critical(mcr_thread_pool_error)
          {
            if (!error) error = std::current_exception();
          }
          failed.store(true, std::memory_order_relaxed);
        }
      }
      in_task_ = false;
    }
    if (error) std::rethrow_exception(error);
#endif
  }

  struct Job {
    void (*invoke)(void*, std::size_t) = nullptr;
    void* ctx = nullptr;
    std::size_t n_tasks = 0;
    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex error_mutex;
    std::exception_ptr error;
  };

  // Every participant (workers and the caller) runs this until the tasks run out.
  static void run(Job& job) noexcept {
    in_task_ = true;
    for (;;) {
      const std::size_t i = job.next.fetch_add(1, std::memory_order_relaxed);
      if (i >= job.n_tasks || job.failed.load(std::memory_order_relaxed)) break;
      try {
        job.invoke(job.ctx, i);
      } catch (...) {
        const std::lock_guard lk(job.error_mutex);
        if (!job.error) job.error = std::current_exception();
        job.failed.store(true, std::memory_order_relaxed);
      }
    }
    in_task_ = false;
  }

  void worker_loop() noexcept {
    std::uint64_t seen = 0;
    for (;;) {
      Job* job;
      {
        std::unique_lock lk(mutex_);
        work_cv_.wait(lk, [&] { return stop_ || generation_ != seen; });
        if (stop_) return;
        seen = generation_;
        job = job_;
      }
      run(*job);
      // The caller cannot start the next job until busy_ reaches 0, so no worker
      // can miss a generation.
      bool last;
      {
        const std::lock_guard lk(mutex_);
        last = --busy_ == 0;
      }
      if (last) done_cv_.notify_one();
    }
  }

  void shutdown() noexcept {
    {
      const std::lock_guard lk(mutex_);
      stop_ = true;
    }
    work_cv_.notify_all();
    for (std::thread& t : workers_)
      if (t.joinable()) t.join();
  }

  static inline thread_local bool in_task_ = false;

  Backend backend_;
  std::size_t size_ = 1;
  std::vector<std::thread> workers_;
  std::mutex submit_mutex_;
  std::mutex mutex_;  // guards job_, busy_, generation_, stop_
  std::condition_variable work_cv_;
  std::condition_variable done_cv_;
  Job* job_ = nullptr;
  std::size_t busy_ = 0;
  std::uint64_t generation_ = 0;
  bool stop_ = false;
};

}  // namespace mcr
