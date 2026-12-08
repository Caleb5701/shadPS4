// SPDX-FileCopyrightText: Copyright 2026 D1 Reimagined contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// D1: background pipeline compiles. A new shader permutation or pipeline key used to be compiled
// on the GPU command thread, so the frame waited for vkCreateGraphicsPipelines (tens to hundreds
// of ms on some drivers): the "shader stutter". With D1_ASYNC_SHADERS on (default; =0 restores
// the synchronous path) the pipeline cache hands the build to a CompileQueue worker and skips
// the draw until the pipeline is ready, so a new effect may appear a few frames late instead of
// freezing the frame. A key skipped more than MaxSkips times is waited for, so nothing stays
// missing if the workers fall behind.
//
// This header has no emulator dependencies, so tests/test_d1_async_compile.cpp builds it alone.

#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Vulkan::D1Async {

/// D1_ASYNC_SHADERS=0 compiles pipelines on the GPU thread, as upstream does.
inline bool Enabled() {
    static const bool on = [] {
        const char* v = std::getenv("D1_ASYNC_SHADERS");
        return !(v && v[0] == '0');
    }();
    return on;
}

/// Workers to use: D1_ASYNC_SHADER_THREADS if set (1-16), else half the cores, at least 1, at
/// most 4 (the GPU and guest threads need the rest).
inline unsigned WorkerCount(unsigned hw = std::thread::hardware_concurrency()) {
    if (const char* v = std::getenv("D1_ASYNC_SHADER_THREADS"); v && v[0] != '\0') {
        const long n = std::strtol(v, nullptr, 10);
        if (n >= 1 && n <= 16) {
            return static_cast<unsigned>(n);
        }
    }
    return std::clamp(hw / 2, 1u, 4u);
}

/// Builds values for keys on worker threads, each key once. Request/Poll/Take/Wait are called
/// from one owner thread (the GPU command thread); the build functions run on the workers and
/// must not touch state the owner changes.
template <typename Key, typename Value, typename Hash = std::hash<Key>>
class CompileQueue {
public:
    static constexpr std::uint32_t MaxSkips = 1000;

    enum class Status { Ready, Pending, MustWait };

    explicit CompileQueue(unsigned workers = WorkerCount()) {
        for (unsigned i = 0; i < std::max(workers, 1u); ++i) {
            threads.emplace_back([this] { Run(); });
        }
    }

    ~CompileQueue() {
        {
            std::scoped_lock lk{mutex};
            stopping = true;
        }
        work_cv.notify_all();
        for (auto& t : threads) {
            t.join();
        }
    }

    CompileQueue(const CompileQueue&) = delete;
    CompileQueue& operator=(const CompileQueue&) = delete;

    /// Queues build for key unless it is already queued or done. Returns Ready when its value can
    /// be taken, Pending when the caller should skip this use, and MustWait when the key has been
    /// skipped MaxSkips times and the caller should Wait() for it.
    Status Request(const Key& key, std::function<Value()> build) {
        std::unique_lock lk{mutex};
        auto [it, is_new] = jobs.try_emplace(key);
        Job& job = it->second;
        if (is_new) {
            job.build = std::move(build);
            queue.push_back(key);
            lk.unlock();
            work_cv.notify_one();
            return Status::Pending;
        }
        return StatusOf(job);
    }

    /// Like Request for a key already requested, without a build function; nullopt when the key
    /// is unknown (never requested, or already taken). Lets the caller make the (costly) build
    /// function only once per key instead of on every skipped use.
    std::optional<Status> Poll(const Key& key) {
        std::scoped_lock lk{mutex};
        const auto it = jobs.find(key);
        if (it == jobs.end()) {
            return std::nullopt;
        }
        return StatusOf(it->second);
    }

    /// Takes a finished value out of the queue; the key is then forgotten.
    std::optional<Value> Take(const Key& key) {
        std::scoped_lock lk{mutex};
        const auto it = jobs.find(key);
        if (it == jobs.end() || !it->second.value) {
            return std::nullopt;
        }
        std::optional<Value> v = std::move(it->second.value);
        jobs.erase(it);
        return v;
    }

    /// Blocks until key's value is built (building it here if no worker has started it), then
    /// takes it. Returns nullopt if key was never requested.
    std::optional<Value> Wait(const Key& key) {
        std::unique_lock lk{mutex};
        auto it = jobs.find(key);
        if (it == jobs.end()) {
            return std::nullopt;
        }
        if (it->second.build) { // still queued: build it on this thread
            auto build = std::move(it->second.build);
            it->second.build = nullptr;
            std::erase(queue, key);
            lk.unlock();
            std::optional<Value> v{build()};
            lk.lock();
            jobs.erase(key);
            return v;
        }
        done_cv.wait(lk, [&] { return jobs.at(key).value.has_value(); });
        it = jobs.find(key);
        std::optional<Value> v = std::move(it->second.value);
        jobs.erase(it);
        return v;
    }

    /// Keys queued or building, not yet taken.
    std::size_t InFlight() const {
        std::scoped_lock lk{mutex};
        return static_cast<std::size_t>(
            std::count_if(jobs.begin(), jobs.end(), [](const auto& j) { return !j.second.value; }));
    }

private:
    struct Job {
        std::function<Value()> build;
        std::optional<Value> value;
        std::uint32_t skips = 0;
    };

    static Status StatusOf(Job& job) {
        if (job.value) {
            return Status::Ready;
        }
        return ++job.skips > MaxSkips ? Status::MustWait : Status::Pending;
    }

    void Run() {
        std::unique_lock lk{mutex};
        while (true) {
            work_cv.wait(lk, [&] { return stopping || !queue.empty(); });
            if (stopping) {
                return;
            }
            const Key key = queue.front();
            queue.pop_front();
            auto build = std::move(jobs.at(key).build);
            jobs.at(key).build = nullptr;
            lk.unlock();
            Value v = build();
            lk.lock();
            if (auto it = jobs.find(key); it != jobs.end()) {
                it->second.value = std::move(v);
            }
            done_cv.notify_all();
        }
    }

    mutable std::mutex mutex;
    std::condition_variable work_cv;
    std::condition_variable done_cv;
    std::unordered_map<Key, Job, Hash> jobs;
    std::deque<Key> queue;
    std::vector<std::thread> threads;
    bool stopping = false;
};

} // namespace Vulkan::D1Async
