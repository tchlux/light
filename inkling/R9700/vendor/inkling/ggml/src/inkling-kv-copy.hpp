#pragma once
#include <cstdint>
// Separate read-only source streams and distinct destinations. Counts are in 16-byte vectors.
struct inkling_copy_layers {
    struct layer {
        void *base;
        uint32_t stride, cell;
    } v[96];
};
struct inkling_copy_pairs {
    struct pair {
        uint32_t src, dst, cells;
    } v[128];
};
extern "C" void inkling_gpu_fork(inkling_copy_layers layers, int nlayer, inkling_copy_pairs pairs, int npair,
                                 int maxvec);
