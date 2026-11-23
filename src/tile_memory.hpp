#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

inline uint64_t tile_memory_bytes(long double bytes) {
    if (!(bytes > 0)) return 0;
    if (bytes >= static_cast<long double>(std::numeric_limits<uint64_t>::max())) return UINT64_MAX;
    return static_cast<uint64_t>(bytes);
}
inline uint64_t tile_memory_add(uint64_t a, uint64_t b) {
    return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}
template<class T> uint64_t tile_vector_bytes(const std::vector<T>& v) {
    return tile_memory_bytes(static_cast<long double>(v.capacity()) * sizeof(T));
}

// Mode-local hints learn allocation/geometry quantities, never mixed process RSS.
struct TileMemoryHint {
    std::deque<std::array<double, 3>> samples;
    void add(double inputPerRow, double edgesPerRow, double edgeBytesPerRow) {
        if (!std::isfinite(inputPerRow) || !std::isfinite(edgesPerRow) || !std::isfinite(edgeBytesPerRow)) return;
        samples.push_back({inputPerRow, edgesPerRow, edgeBytesPerRow});
        if (samples.size() > 32) samples.pop_front();
    }
    double value(size_t component, double fallback) const {
        if (samples.size() < 4) return fallback;
        double result = 0;
        for (const auto& s : samples) result = std::max(result, s[component]);
        return result * 1.15;
    }
};

class TileMemoryLedger : public std::enable_shared_from_this<TileMemoryLedger> {
public:
    struct Entry {
        uint64_t peak = 0, live = 0;
        std::string mode;
        double inputPerRow = 0, edgesPerRow = 0, edgeBytesPerRow = 0;
        bool sample = false;
    };
    struct Snapshot {
        uint64_t baseline = 0, persistent = 0, queued = 0, peaks = 0, live = 0, growth = 0;
        std::map<int32_t, Entry> jobs;
        uint64_t model() const {
            return tile_memory_add(tile_memory_add(baseline, persistent), tile_memory_add(queued, peaks));
        }
        bool fits(uint64_t candidate, uint64_t budget, uint64_t rss, bool rssValid) const {
            if (tile_memory_add(model(), candidate) > budget) return false;
            return !rssValid || tile_memory_add(tile_memory_add(rss, growth), candidate) <= budget;
        }
        bool preservesHead(int32_t head, uint64_t headPeak, uint64_t candidate, uint64_t budget) const {
            uint64_t total = tile_memory_add(tile_memory_add(baseline, persistent), queued);
            total = tile_memory_add(total, tile_memory_add(headPeak, candidate));
            for (const auto& job : jobs) if (job.first > head) total = tile_memory_add(total, job.second.peak);
            return total <= budget;
        }
    };
    struct QueueCharge {
        std::shared_ptr<TileMemoryLedger> ledger;
        uint64_t bytes;
        QueueCharge(std::shared_ptr<TileMemoryLedger> owner, uint64_t n) : ledger(std::move(owner)), bytes(n) {}
        ~QueueCharge() { std::lock_guard<std::mutex> lock(ledger->mutex_); ledger->queued_.erase(this); }
    };
    Snapshot snapshot(bool includeJobs = true) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return snapshotLocked(includeJobs);
    }
    // Check and reserve under the same lock as worker refinements and queue transfers.
    bool reserve(int32_t ticket, uint64_t peak, const std::string& mode,
        uint64_t budget = 0, uint64_t rss = 0, bool rssValid = false, bool force = false,
        int32_t skippedHead = -1, uint64_t skippedPeak = 0) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (budget && !force) {
            const auto s = snapshotLocked(false);
            if (!s.fits(peak, budget, rss, rssValid)) return false;
            if (skippedHead >= 0) {
                uint64_t total = tile_memory_add(tile_memory_add(s.baseline, s.persistent), s.queued);
                total = tile_memory_add(total, tile_memory_add(skippedPeak, peak));
                for (const auto& job : jobs_) if (job.first > skippedHead) total = tile_memory_add(total, job.second.peak);
                if (total > budget) return false;
            }
        }
        jobs_.emplace(ticket, Entry{peak, 0, mode, 0, 0, 0, false});
        return true;
    }
    void clearActive() {
        std::lock_guard<std::mutex> lock(mutex_);
        jobs_.clear();
    }
    void baseline(uint64_t rss) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto s = snapshotLocked(false);
        const uint64_t owned = tile_memory_add(s.persistent, s.queued);
        baseline_ = rss > owned ? rss - owned : 0;
    }
    void update(int32_t ticket, uint64_t live, uint64_t peak) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = jobs_.find(ticket);
        if (it != jobs_.end()) { it->second.live = live; it->second.peak = std::max(live, peak); }
    }
    void sample(int32_t ticket, double inputPerRow, double edgesPerRow, double edgeBytesPerRow = 0) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = jobs_.find(ticket);
        if (it != jobs_.end()) {
            it->second.inputPerRow = inputPerRow; it->second.edgesPerRow = edgesPerRow; it->second.edgeBytesPerRow = edgeBytesPerRow; it->second.sample = true;
        }
    }
    void finish(int32_t ticket) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = jobs_.find(ticket);
        if (it == jobs_.end()) return;
        Entry entry = std::move(it->second);
        jobs_.erase(it);
        // Learning is optional; allocation failure must not leak a reservation
        // or prevent worker cleanup and writer shutdown.
        if (entry.sample) {
            try { hints_[entry.mode].add(entry.inputPerRow, entry.edgesPerRow, entry.edgeBytesPerRow); }
            catch (const std::bad_alloc&) {}
        }
    }
    TileMemoryHint hint(const std::string& mode) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = hints_.find(mode); return it == hints_.end() ? TileMemoryHint{} : it->second;
    }
    void persistent(uint32_t key, uint64_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (bytes) persistent_[key] = bytes; else persistent_.erase(key);
    }
    std::shared_ptr<QueueCharge> transfer(int32_t ticket, uint64_t bytes) {
        auto charge = std::make_shared<QueueCharge>(shared_from_this(), bytes);
        std::lock_guard<std::mutex> lock(mutex_);
        queued_[charge.get()] = bytes;
        auto it = jobs_.find(ticket);
        if (it != jobs_.end()) it->second.peak = std::max(it->second.live,
            it->second.peak > bytes ? it->second.peak - bytes : 0);
        return charge;
    }
private:
    Snapshot snapshotLocked(bool includeJobs) const {
        Snapshot s; s.baseline = baseline_;
        if (includeJobs) s.jobs = jobs_;
        for (const auto& b : persistent_) s.persistent = tile_memory_add(s.persistent, b.second);
        for (const auto& q : queued_) s.queued = tile_memory_add(s.queued, q.second);
        for (const auto& j : jobs_) {
            s.peaks = tile_memory_add(s.peaks, j.second.peak);
            s.live = tile_memory_add(s.live, j.second.live);
            s.growth = tile_memory_add(s.growth, j.second.peak - j.second.live);
        }
        return s;
    }
    mutable std::mutex mutex_;
    uint64_t baseline_ = 0;
    std::map<int32_t, Entry> jobs_;
    std::map<uint32_t, uint64_t> persistent_;
    std::map<const QueueCharge*, uint64_t> queued_;
    std::map<std::string, TileMemoryHint> hints_;
};

// Pure selection policy: tickets never change when admissions are reordered.
class TileAdmissionQueue {
public:
    explicit TileAdmissionQueue(size_t n, size_t limit) : states_(n, 0), limit_(limit), window_(2 * limit) {}
    size_t pending() const {
        size_t i = pending_; while (i < states_.size() && states_[i] != 0) ++i; return i;
    }
    size_t head() const { return head_; }
    bool done() const { return pending() == states_.size(); }
    bool draining() const { return bypasses_ >= limit_; }
    template<class Estimate, class Fits, class PreservesHead>
    size_t select(bool capped, bool ordered, bool idle, bool oversized,
        Estimate estimate, Fits fits, PreservesHead preservesHead) const {
        const size_t first = pending();
        if (first == states_.size()) return first;
        const size_t end = std::min(states_.size(), ordered ? head_ + window_ : first + window_);
        if (first >= end) return states_.size();
        if (!capped) return first;
        if (fits(estimate(first))) return first;
        if (idle) return first; // Best-effort oversized/pressure escape.
        if (oversized || draining()) return states_.size();
        uint64_t blockingPeak = estimate(first);
        for (size_t i = first + 1; i < end; ++i) {
            if (states_[i] != 0) continue;
            const uint64_t bytes = estimate(i);
            // Every skipped ticket can later become the writer's blocking head.
            // Reserving only the oldest one can strand a larger intermediate job
            // behind queued results produced by this admission.
            if (fits(bytes) && (!ordered || preservesHead(blockingPeak, bytes))) return i;
            blockingPeak = std::max(blockingPeak, bytes);
        }
        return states_.size();
    }
    void admit(size_t job) {
        const size_t first = pending();
        if (job != first) ++bypasses_;
        states_.at(job) = 1;
        pending_ = pending();
        if (pending_ != first) bypasses_ = 0;
    }
    void finish(size_t job) {
        states_.at(job) = 2;
        while (head_ < states_.size() && states_[head_] == 2) ++head_;
    }
    size_t sentinel() const { return states_.size(); }
private:
    std::vector<uint8_t> states_;
    size_t limit_, window_, pending_ = 0, head_ = 0, bypasses_ = 0;
};
