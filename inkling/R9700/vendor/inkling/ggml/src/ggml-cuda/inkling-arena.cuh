#pragma once
// Single-adapter backing store. Tensor lifetimes and temporary workspace can
// change shape inside this allocation without requesting new device memory.
struct inkling_device_arena {
    std::mutex mutex;
    uint8_t *base = nullptr;
    size_t bytes = 0;
    std::map<size_t, size_t> holes, live;
    size_t take(size_t size) {
        size = (std::max<size_t>(size, 1) + 255) & ~size_t(255);
        auto best = holes.end();
        for (auto it = holes.begin(); it != holes.end(); ++it)
            if (it->second >= size && (best == holes.end() || it->second < best->second)) best = it;
        if (best == holes.end()) return SIZE_MAX;
        const auto [offset, length] = *best;
        holes.erase(best);
        if (length > size) holes.emplace(offset + size, length - size);
        live.emplace(offset, size);
        return offset;
    }
    void put(size_t offset) {
        size_t length = live.at(offset);
        live.erase(offset);
        auto next = holes.lower_bound(offset);
        if (next != holes.end() && next->first == offset + length) {
            length += next->second;
            next = holes.erase(next);
        }
        if (next != holes.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == offset) {
                prev->second += length;
                return;
            }
        }
        holes.emplace(offset, length);
    }
};
static inkling_device_arena inkling_arena;
static std::atomic<uint64_t> arena_reservations{0}, gpu_backend_creations{0};
extern "C" uint64_t inkling_arena_reservations() { return arena_reservations.load(); }
extern "C" uint64_t inkling_gpu_backend_creations() { return gpu_backend_creations.load(); }
extern "C" bool inkling_reserve_arena(size_t bytes) {
    auto &a = inkling_arena;
    if (a.base || cudaMalloc((void **)&a.base, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    // Commit the entire backing before publishing readiness so WDDM can
    // account for pages that have not yet been used by the graph.
    if (cudaMemset(a.base, 0, bytes) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaFree(a.base);
        a.base = nullptr;
        return false;
    }
    ++arena_reservations;
    a.bytes = bytes;
    a.holes.emplace(0, bytes);
    return true;
}
extern "C" void inkling_release_arena() {
    auto &a = inkling_arena;
    if (!a.base) return;
    release_inkling_backend();
    GGML_ASSERT(a.live.empty());
    CUDA_CHECK(cudaFree(a.base));
    a.holes.clear();
    a.base = nullptr;
    a.bytes = 0;
}
extern "C" size_t inkling_arena_largest() {
    std::lock_guard<std::mutex> lock(inkling_arena.mutex);
    size_t largest = 0;
    for (auto span : inkling_arena.holes) largest = std::max(largest, span.second);
    return largest;
}
static cudaError_t inkling_device_free(void *ptr) {
    auto &a = inkling_arena;
    auto offset = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(a.base);
    if (!a.base || offset >= a.bytes) return cudaFree(ptr);
    // cudaFree normally waits for outstanding uses of this pointer.
    auto status = cudaDeviceSynchronize();
    if (status != cudaSuccess) return status;
    std::lock_guard<std::mutex> lock(a.mutex);
    a.put(offset);
    return cudaSuccess;
}
