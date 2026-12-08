// SPDX-FileCopyrightText: Copyright 2026 D1 Reimagined contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// Checks the D1 background compile queue (src/video_core/renderer_vulkan/d1_async_compile.h).
// Builds alone, like the other test_d1_*:
//   c++ -std=c++20 -O2 -pthread -I src tests/test_d1_async_compile.cpp && ./a.out

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include "video_core/renderer_vulkan/d1_async_compile.h"

using namespace Vulkan::D1Async;
using Queue = CompileQueue<int, int>;
using namespace std::chrono_literals;

static void TestBuildsOnceAndSkipsWhilePending() {
    Queue q{2};
    std::atomic<int> builds{0};
    std::atomic<bool> release{false};
    auto slow = [&] {
        ++builds;
        while (!release) {
            std::this_thread::sleep_for(1ms);
        }
        return 42;
    };
    assert(q.Request(1, slow) == Queue::Status::Pending);
    assert(q.Request(1, slow) == Queue::Status::Pending); // same key: not queued again
    assert(!q.Take(1));
    release = true;
    const auto v = q.Wait(1);
    assert(v && *v == 42);
    assert(builds == 1);
    assert(q.InFlight() == 0);
}

static void TestReadyThenTake() {
    Queue q{1};
    assert(q.Request(7, [] { return 7; }) == Queue::Status::Pending);
    for (int i = 0; i < 2000 && q.Request(7, nullptr) != Queue::Status::Ready; ++i) {
        std::this_thread::sleep_for(1ms);
    }
    const auto v = q.Take(7);
    assert(v && *v == 7);
    assert(!q.Take(7)); // forgotten once taken
}

static void TestMustWaitAfterMaxSkips() {
    Queue q{1};
    std::atomic<bool> release{false};
    q.Request(1, [&] {
        while (!release) {
            std::this_thread::sleep_for(1ms);
        }
        return 1;
    });
    q.Request(2, [] { return 2; }); // queued behind the blocked worker
    Queue::Status s = Queue::Status::Pending;
    for (std::uint32_t i = 0; i <= Queue::MaxSkips; ++i) {
        s = q.Request(2, nullptr);
    }
    assert(s == Queue::Status::MustWait);
    const auto v = q.Wait(2); // still queued: built on this thread, no deadlock
    assert(v && *v == 2);
    release = true;
    assert(*q.Wait(1) == 1);
}

static void TestWaitUnknownKey() {
    Queue q{1};
    assert(!q.Wait(99));
}

static void TestManyKeys() {
    Queue q{4};
    for (int k = 0; k < 500; ++k) {
        q.Request(k, [k] { return k * 2; });
    }
    for (int k = 0; k < 500; ++k) {
        const auto v = q.Wait(k);
        assert(v && *v == k * 2);
    }
    assert(q.InFlight() == 0);
}

static void TestDestroyWithQueuedWork() {
    Queue q{1};
    for (int k = 0; k < 50; ++k) {
        q.Request(k, [] {
            std::this_thread::sleep_for(1ms);
            return 0;
        });
    }
} // destructor must join without running the whole queue or hanging

static void TestWorkerCount() {
    assert(WorkerCount(1) == 1);
    assert(WorkerCount(8) == 4);
    assert(WorkerCount(32) == 4);
    assert(WorkerCount(0) == 1);
}

int main() {
    TestBuildsOnceAndSkipsWhilePending();
    TestReadyThenTake();
    TestMustWaitAfterMaxSkips();
    TestWaitUnknownKey();
    TestManyKeys();
    TestDestroyWithQueuedWork();
    if (!std::getenv("D1_ASYNC_SHADER_THREADS")) {
        TestWorkerCount();
    }
    std::puts("test_d1_async_compile: ok");
    return 0;
}
