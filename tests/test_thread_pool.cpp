#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <stdexcept>
#include <thread>
#include <vector>

#include "mcr/thread_pool.hpp"

namespace {

// Runs n tasks and checks every index ran exactly once.
void expect_each_task_once(mcr::ThreadPool& pool, std::size_t n) {
  std::vector<std::atomic<int>> hits(n);
  pool.parallel_for(n, [&](std::size_t i) { hits[i].fetch_add(1, std::memory_order_relaxed); });
  for (std::size_t i = 0; i < n; ++i) ASSERT_EQ(hits[i].load(), 1) << "task " << i << " of " << n;
}

}  // namespace

TEST(ThreadPool, SizeCountsTheCaller) {
  EXPECT_EQ(mcr::ThreadPool(1).size(), 1u);
  EXPECT_EQ(mcr::ThreadPool(4).size(), 4u);
  EXPECT_GE(mcr::ThreadPool().size(), 1u);
}

TEST(ThreadPool, RunsEveryTaskExactlyOnce) {
  for (std::size_t threads : {1u, 2u, 3u, 8u}) {
    mcr::ThreadPool pool(threads);
    for (std::size_t n : {0u, 1u, 2u, 7u, 8u, 9u, 1000u, 100'003u}) expect_each_task_once(pool, n);
  }
}

TEST(ThreadPool, ReusableAcrossManyCalls) {
  mcr::ThreadPool pool(4);
  for (int round = 0; round < 2000; ++round) expect_each_task_once(pool, 5);
}

TEST(ThreadPool, UsesMoreThanOneThread) {
  mcr::ThreadPool pool(4);
  // Each task waits until a second thread has started a task, so this only
  // finishes if at least two threads take part.
  std::atomic<int> started{0};
  pool.parallel_for(2, [&](std::size_t) {
    started.fetch_add(1);
    while (started.load() < 2) std::this_thread::yield();
  });
  EXPECT_EQ(started.load(), 2);
}

TEST(ThreadPool, RethrowsTaskExceptionAndStaysUsable) {
  mcr::ThreadPool pool(4);
  std::atomic<int> ran{0};
  EXPECT_THROW(pool.parallel_for(1000,
                                 [&](std::size_t i) {
                                   ran.fetch_add(1);
                                   if (i == 17) throw std::runtime_error("task 17");
                                 }),
               std::runtime_error);
  EXPECT_GE(ran.load(), 1);
  expect_each_task_once(pool, 1000);
}

TEST(ThreadPool, KeepsFirstExceptionWhenManyThrow) {
  mcr::ThreadPool pool(4);
  try {
    pool.parallel_for(100, [](std::size_t) { throw std::logic_error("every task"); });
    FAIL() << "expected an exception";
  } catch (const std::logic_error& e) {
    EXPECT_STREQ(e.what(), "every task");
  }
}

TEST(ThreadPool, NestedCallRunsInlineWithoutDeadlock) {
  mcr::ThreadPool pool(4);
  constexpr std::size_t kOuter = 16, kInner = 50;
  std::vector<std::atomic<int>> hits(kOuter * kInner);
  pool.parallel_for(kOuter, [&](std::size_t i) {
    pool.parallel_for(kInner, [&](std::size_t j) { hits[i * kInner + j].fetch_add(1); });
  });
  for (std::size_t k = 0; k < hits.size(); ++k) ASSERT_EQ(hits[k].load(), 1) << k;
}

TEST(ThreadPool, ConcurrentSubmittersAreSerialised) {
  mcr::ThreadPool pool(4);
  constexpr std::size_t kTasks = 10'000;
  std::vector<std::atomic<int>> a(kTasks), b(kTasks);
  auto submit = [&](std::vector<std::atomic<int>>& hits) {
    for (int round = 0; round < 50; ++round)
      pool.parallel_for(kTasks, [&](std::size_t i) { hits[i].fetch_add(1); });
  };
  std::thread t1(submit, std::ref(a)), t2(submit, std::ref(b));
  t1.join();
  t2.join();
  for (std::size_t i = 0; i < kTasks; ++i) {
    ASSERT_EQ(a[i].load(), 50) << i;
    ASSERT_EQ(b[i].load(), 50) << i;
  }
}

TEST(ThreadPool, DestroyedWhileIdle) {
  for (int i = 0; i < 100; ++i) mcr::ThreadPool pool(3);
}
