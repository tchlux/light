#pragma once
#include <map>
#include <string>
#include <vector>
// Record one complete unfenced step. The host reads the events after normal step synchronization.
struct inkling_device_interval {
    cudaEvent_t start, stop;
    std::string key;
};
static thread_local std::vector<inkling_device_interval> inkling_intervals;
static thread_local bool inkling_collect = false;
extern "C" void light_inkling_mark_step(bool start) {
    if (start) {
        inkling_collect = true;
        return;
    }
    inkling_collect = false;
    std::map<std::string, std::pair<int, double>> sums;
    for (auto &r : inkling_intervals) {
        float elapsed = 0;
        hipEventElapsedTime(&elapsed, r.start, r.stop);
        auto &s = sums[r.key];
        ++s.first;
        s.second += elapsed;
        hipEventDestroy(r.start);
        hipEventDestroy(r.stop);
    }
    for (auto &p : sums)
        fprintf(stderr, "INKLING_EVENT %s %d %.4f\n", p.first.c_str(), p.second.first, p.second.second);
    inkling_intervals.clear();
}
struct inkling_event_scope {
    cudaStream_t stream;
    cudaEvent_t stop = nullptr;
    inkling_event_scope(cudaStream_t str, const ggml_tensor *node) : stream(str) {
        if (!inkling_collect)
            return;
        std::string key = ggml_op_name(node->op);
        if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) {
            auto *w = node->src[0];
            key += "/" + std::string(ggml_type_name(w->type)) + "/" + std::to_string(w->ne[0]) + "x" +
                   std::to_string(w->ne[1]);
        }
        cudaEvent_t start;
        CUDA_CHECK(hipEventCreate(&start));
        CUDA_CHECK(hipEventCreate(&stop));
        inkling_intervals.push_back({start, stop, key});
        CUDA_CHECK(cudaEventRecord(start, stream));
    }
    ~inkling_event_scope() {
        if (stop)
            CUDA_CHECK(cudaEventRecord(stop, stream));
    }
};
