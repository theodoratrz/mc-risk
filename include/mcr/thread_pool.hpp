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
// Rules:
// - parallel_for blocks until every task has finished.
// - If tasks throw, the remaining unstarted tasks are skipped and the first
//   exception caught is rethrown on the calling thread. The pool stays usable.
// - A parallel_for issued from inside a task (on any pool) runs inline on that
//   thread instead of deadlocking.
// - Calls from different threads on the same pool are serialised.

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace mcr {

class ThreadPool {
 public:
  // Total threads including the caller; 0 means std::thread::hardware_concurrency().
  explicit ThreadPool(std::size_t n_threads = 0) {
    if (n_threads == 0) n_threads = std::max<std::size_t>(1, std::thread::hardware_concurrency());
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

  [[nodiscard]] std::size_t size() const noexcept { return workers_.size() + 1; }

  // Calls f(i) once for every i in [0, n_tasks).
  template <class F>
  void parallel_for(std::size_t n_tasks, F&& f) {
    if (n_tasks == 0) return;
    if (workers_.empty() || n_tasks == 1 || in_task_) {
      for (std::size_t i = 0; i < n_tasks; ++i) f(i);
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
