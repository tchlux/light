#ifndef LIGHT_DFLASH_H
#define LIGHT_DFLASH_H
#include "light_executor.h"
#include "light_sampling.h"
#include <iosfwd>

struct light_dflash;
// This native implementation loads the Q8_0 DFlash2 checkpoint with its source
// config.json. Calls are serialized; request caches can share weights/scratch.
light_status light_dflash_load(light_dflash **out, const char *weights_path,
    const char *config_path, light_native_model *target, uint32_t maximum_rows);
void light_dflash_free(light_dflash *draft);
void light_dflash_reset(light_dflash *draft);
// Begin rebuilding a ring at an absolute position. Append a full window
// before exposing its state to a proposal or checkpoint.
constexpr uint32_t LIGHT_DFLASH_WINDOW = 2048u;
void light_dflash_begin_window(light_dflash *draft, uint32_t position);
uint32_t light_dflash_position(const light_dflash *draft);
// Select one of two request caches. First selection of slot 1 reserves 40 MiB;
// servers must do this before measuring their startup memory budget.
light_status light_dflash_select_cache(light_dflash *draft, uint32_t slot);
// Pause/resume within one model lifetime. Transfers the complete KV ring and
// validates its position. Scratch buffers are reconstructed by the next proposal.
// No device allocation; restore failure invalidates the draft position.
light_status light_dflash_transfer_cache(light_dflash *draft, std::iostream &file,
    bool restore, uint32_t expected_position);
size_t light_dflash_cache_bytes();
light_status light_dflash_copy_cache(light_dflash *draft, unsigned char *host,
    bool restore, uint32_t position);
// Accepted post-block features [5, stride,5120], at the current draft position.
light_status light_dflash_append(light_dflash *draft, const float *features,
    uint32_t stride, uint32_t rows);
// Includes the pending anchor at slot zero; returns rows-1 conditional proposals.
light_status light_dflash_propose(light_dflash *draft, uint32_t anchor,
    uint32_t rows, double temperature, std::mt19937_64 &rng,
    std::vector<light::sampling::proposal> &proposals,
    double presence_penalty = 0.0, const light::sampling::history *generated = nullptr);
// Cache slots 0 and 1. Combined rows must fit the loaded workspace.
light_status light_dflash_propose_pair(light_dflash *draft,
    const uint32_t anchors[2], const uint32_t rows[2], const double temperatures[2],
    std::mt19937_64 *const rngs[2], std::vector<light::sampling::proposal> proposals[2],
    const double *presence_penalties = nullptr,
    const light::sampling::history *const *generated = nullptr);

light_status light_dflash_propose_group(light_dflash *draft, uint32_t lanes, const uint32_t *slots,
    const uint32_t *anchors, const uint32_t *rows, const double *temperatures,
    std::mt19937_64 *const *rngs, std::vector<light::sampling::proposal> *proposals,
    const double *presence_penalties = nullptr,
    const light::sampling::history *const *generated = nullptr);

extern "C" {
light_status light_executor_embed_device(light_native_model *model,
    const uint32_t *tokens, uint32_t count, float *output);
light_status light_executor_project_device(light_native_model *model,
    const float *hidden, uint32_t count, float *logits);
light_status light_dflash_pack_features(float *out, const float *features,
    uint32_t rows, uint32_t stride);
light_status light_dflash_rope(float *out, const float *input, uint32_t rows,
    uint32_t heads, uint32_t position);
light_status light_dflash_conv(float *out, const float *input, const float *base,
    const float *dynamic, uint32_t rows, uint32_t stage);
light_status light_dflash_store(void *cache, const float *key, const float *value,
    uint32_t rows, uint32_t position);
light_status light_dflash_attention(float *out, float *query, const float *key,
    const float *value, const void *cache, void *linear_cache, void *mask,
    uint32_t rows, uint32_t position);
}
#endif
