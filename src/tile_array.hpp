#pragma once

#include "utils_sys.hpp"

#include <sys/mman.h>
#include <fcntl.h>

// File-backed storage for raster planes that outlive one scheduled job.
template<class T>
class TileArray {
    static_assert(std::is_trivially_copyable_v<T>);
public:
    TileArray() = default;
    TileArray(TileArray&& other) noexcept
        : memory_(std::move(other.memory_)), path_(std::move(other.path_)),
          mapped_(std::exchange(other.mapped_, nullptr)), size_(std::exchange(other.size_, 0)) {}
    TileArray& operator=(TileArray&& other) noexcept {
        if (this != &other) {
            clear();
            memory_ = std::move(other.memory_);
            path_ = std::move(other.path_);
            mapped_ = std::exchange(other.mapped_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }
    ~TileArray() { clear(); }

    void setFile(std::filesystem::path path) { path_ = std::move(path); }
    void assign(size_t n, T value) {
        clear();
        if (path_.empty()) {
            memory_.assign(n, value);
            size_ = n;
            return;
        }
        if (!n) return;
        if (n > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) / sizeof(T)) {
            error("Raster scratch: array is too large");
        }
        const size_t bytes = n * sizeof(T);
        const int fd = ::open(path_.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
        if (fd < 0) error("Raster scratch: cannot open %s", path_.c_str());
        // Reserve blocks up front so a full scratch volume reports an error
        // before writes to a mapped page.
#if defined(__linux__)
        const int status = ::posix_fallocate(fd, 0, bytes);
#else
        const int status = ::ftruncate(fd, bytes) == 0 ? 0 : errno;
#endif
        void* map = status == 0 ? ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)
            : MAP_FAILED;
        const int saved = status ? status : errno;
        ::close(fd);
        if (map == MAP_FAILED) {
            ::unlink(path_.c_str());
            error("Raster scratch: cannot allocate %s: %s", path_.c_str(), std::strerror(saved));
        }
        mapped_ = static_cast<T*>(map);
        size_ = n;
        if (value != T{}) std::fill_n(mapped_, n, value);
    }
    void clear() noexcept {
        if (mapped_) {
            ::munmap(mapped_, size_ * sizeof(T));
            ::unlink(path_.c_str());
            mapped_ = nullptr;
        }
        memory_.clear();
        size_ = 0;
    }
    void discardPages() const {
        if (mapped_) ::madvise(mapped_, size_ * sizeof(T), MADV_DONTNEED);
    }
    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    const T* begin() const { return mapped_ ? mapped_ : memory_.data(); }
    const T* end() const { return size_ ? begin() + size_ : begin(); }
    T& operator[](size_t i) { return mapped_ ? mapped_[i] : memory_[i]; }
    const T& operator[](size_t i) const { return begin()[i]; }

private:
    std::vector<T> memory_;
    std::filesystem::path path_;
    T* mapped_ = nullptr;
    size_t size_ = 0;
};
