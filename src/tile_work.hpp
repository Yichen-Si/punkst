#pragma once

#include "tile_memory.hpp"
#include "utils_sys.hpp"

#include <array>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <exception>
#include <tbb/task_arena.h>
#include <tbb/task_group.h>
#include <tbb/parallel_for.h>

class TileOutputScratch {
public:
    explicit TileOutputScratch(const std::filesystem::path& parent, uint64_t budget = 0, size_t concurrency = 1)
        : parent_(parent), limit_(budget
            ? std::clamp<uint64_t>(budget / 16 / concurrency / concurrency, 4 << 10, 1 << 20)
            : (1 << 20)) {}

    size_t limit() const { return limit_; }

    std::filesystem::path path(size_t job, size_t chunk) {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (!scratch_.enabled) scratch_.init(parent_);
        return scratch_.path / (std::to_string(job) + "." + std::to_string(chunk));
    }

private:
    std::filesystem::path parent_;
    size_t limit_;
    ScopedTempDir scratch_;
    std::mutex mutex_;
};

class TileOutputChunk {
public:
    void append(const char* data, size_t bytes, TileOutputScratch& scratch, size_t job, size_t chunk) {
        if (file_.empty() && bytes <= scratch.limit() - buffer_.size()) {
            buffer_.append(data, bytes);
        } else {
            if (file_.empty()) {
                file_ = scratch.path(job, chunk);
                stream_.open(file_, std::ios::binary);
                stream_.write(buffer_.data(), buffer_.size());
                std::string().swap(buffer_);
            }
            stream_.write(data, bytes);
            if (!stream_) error("Tile output: cannot write scratch file %s", file_.c_str());
        }
        size_ += bytes;
    }

    uint64_t size() const { return size_; }
    uint64_t rows = 0;

    void seal() {
        if (stream_.is_open()) {
            stream_.close();
            if (!stream_) error("Tile output: cannot close scratch file %s", file_.c_str());
        }
    }

    void write(FILE* fp, int fd) {
        writeTo([&](const char* data, size_t size) {
            if (size && (fp ? std::fwrite(data, 1, size, fp) != size : !write_all(fd, data, size))) {
                error("Tile output: write failed");
            }
        });
    }

    void write(std::ostream& out) {
        writeTo([&](const char* data, size_t size) {
            out.write(data, size);
            if (!out) error("Tile output: write failed");
        });
    }

private:
    template<class Send>
    void writeTo(Send send) {
        if (file_.empty()) {
            send(buffer_.data(), buffer_.size());
            return;
        }
        seal();
        std::ifstream in(file_, std::ios::binary);
        std::array<char, 64 << 10> buffer;
        for (uint64_t done = 0; done < size_;) {
            const size_t count = std::min<uint64_t>(size_ - done, buffer.size());
            if (!in.read(buffer.data(), count)) error("Tile output: cannot read %s", file_.c_str());
            send(buffer.data(), count);
            done += count;
        }
        in.close();
        std::filesystem::remove(file_);
    }

    std::filesystem::path file_;
    std::ofstream stream_;
    std::string buffer_;
    uint64_t size_ = 0;
};

// Only the coordinator waits for memory. Work admitted to the arena can use
// parallel_for or task_group without waiting for a second reservation.
class TileWorkScheduler {
public:
    TileWorkScheduler(int threads, uint64_t budget)
        : threads_(std::max(1, threads)), budget_(budget), arena_(threads_, 0) {}

    size_t slots() const { return static_cast<size_t>(threads_); }
    uint64_t budget() const { return budget_; }

    template<class Job>
    struct Admission {
        Job job;
        uint64_t bytes;
        uint64_t number;
    };

    template<class Estimate, class Work>
    void run(size_t count, const char* phase, Estimate estimate, Work work, bool* warnedOversized = nullptr) {
        if (count == 0) return;
        if (count > INT32_MAX) error("%s: too many jobs", phase);
        const size_t limit = std::min(count, slots());
        TileAdmissionQueue pending(count, limit);
        const auto charge = [&](size_t job) { return budget_ ? estimate(job) : uint64_t{0}; };
        runSelected(limit, phase, [&] { return pending.done(); },
            [&](auto fits, bool idle, uint64_t baseline) -> std::optional<Admission<size_t>> {
                const bool oversized = budget_ &&
                    tile_memory_add(baseline, charge(pending.pending())) > budget_;
                const size_t job = pending.select(budget_ != 0, false, idle, oversized, charge, fits,
                    [](uint64_t, uint64_t) { return true; });
                if (job == count) return std::nullopt;
                pending.admit(job);
                return Admission<size_t>{job, charge(job), job};
            }, work, [&](size_t job) { pending.finish(job); }, warnedOversized);
    }

    // Selection and completion callbacks run on the same lock. Select consumes
    // one pending job when it returns a reservation. An idle arena must always
    // admit a pending job so an unattainable target cannot stall the pipeline.
    template<class Done, class Select, class Work, class Finish>
    double runSelected(size_t limit, const char* phase, Done done, Select select, Work work,
        Finish finish, bool* warnedOversized = nullptr) {
        TileMemoryLedger ledger;
        const auto initialRss = budget_ ? process_rss_bytes() : std::nullopt;
        ledger.baseline(initialRss.value_or(0));
        auto rss = initialRss;
        auto sampled = std::chrono::steady_clock::now();
        std::chrono::duration<double> memoryWait{};

        tbb::task_group jobs;
        std::mutex mutex;
        std::condition_variable changed;
        std::vector<bool> occupied(limit, false);
        size_t active = 0;
        bool alone = false;
        std::exception_ptr failure;
        bool warnedForRun = false;
        bool& warned = warnedOversized ? *warnedOversized : warnedForRun;

        std::unique_lock<std::mutex> lock(mutex);
        try {
            while (!failure && !done()) {
                if (active == limit) {
                    changed.wait(lock);
                    continue;
                }
                if (budget_) {
                    const auto now = std::chrono::steady_clock::now();
                    if (now - sampled >= std::chrono::milliseconds(50)) {
                        rss = process_rss_bytes();
                        sampled = now;
                    }
                }
                const auto snapshot = budget_ ? ledger.snapshot(false) : TileMemoryLedger::Snapshot{};
                const auto fits = [&](uint64_t bytes) {
                    return !budget_ || snapshot.fits(bytes, budget_, rss.value_or(0), rss.has_value());
                };
                auto admission = alone ? std::nullopt : select(fits, active == 0, snapshot.baseline);
                if (!admission) {
                    const auto blocked = std::chrono::steady_clock::now();
                    changed.wait_for(lock, std::chrono::milliseconds(50));
                    memoryWait += std::chrono::steady_clock::now() - blocked;
                    continue;
                }

                size_t slot = 0;
                while (occupied[slot]) ++slot;
                if (budget_) {
                    alone = active == 0 && !fits(admission->bytes);
                    if (alone && !warned) {
                        warning("%s: RAM target cannot fit job %" PRIu64 " (estimated %.3f GB); running it alone",
                            phase, admission->number, admission->bytes / 1e9);
                        warned = true;
                    }
                    // The coordinator is the sole owner of the ledger. Selection
                    // already checked this reservation against the current snapshot.
                    ledger.reserve(static_cast<int32_t>(slot), admission->bytes, phase);
                }

                occupied[slot] = true;
                ++active;
                lock.unlock();
                try {
                    arena_.execute([&] {
                        jobs.run([&, job = std::move(admission->job), slot] {
                            std::exception_ptr exception;
                            try {
                                work(job, slot);
                            } catch (...) {
                                exception = std::current_exception();
                            }
                            std::lock_guard<std::mutex> guard(mutex);
                            if (exception && !failure) failure = exception;
                            if (budget_) ledger.finish(static_cast<int32_t>(slot));
                            occupied[slot] = false;
                            finish(job);
                            --active;
                            if (active == 0) alone = false;
                            changed.notify_one();
                        });
                    });
                } catch (...) {
                    lock.lock();
                    throw;
                }
                lock.lock();
            }
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
        lock.unlock();
        arena_.execute([&] { jobs.wait(); });
        if (failure) std::rethrow_exception(failure);
        return memoryWait.count();
    }

private:
    int threads_;
    uint64_t budget_;
    tbb::task_arena arena_;
};
