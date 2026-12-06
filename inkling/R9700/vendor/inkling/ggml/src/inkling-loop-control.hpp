// Inkling's per-channel loop controller. The same callback identifies this private
// graph node to the HIP backend and implements its CPU fallback.
#pragma once
#include "ggml.h"
#include <cmath>
inline void inkling_control_cpu(ggml_tensor *out, int ith, int nth, void *) {
    const float *gain = static_cast<const float *>(out->src[0]->data);
    const float *forget = static_cast<const float *>(out->src[1]->data);
    const float *input = static_cast<const float *>(out->src[2]->data);
    const float *message = static_cast<const float *>(out->src[3]->data);
    float *result = static_cast<float *>(out->data);
    for (int64_t i = ith; i < ggml_nelements(out); i += nth)
        result[i] = (1.f - std::tanh(forget[i])) * input[i] + std::tanh(gain[i]) * message[i];
}
#include <algorithm>
#include <limits>
// src[0] contains learned queries. Remaining sources are residual states in score order.
inline void inkling_mix_cpu(ggml_tensor *out, int ith, int nth, void *) {
    const int h = out->ne[0], nq = out->ne[1];
    int count = 0;
    while (count + 1 < GGML_MAX_SRC && out->src[count + 1])
        ++count;
    for (int col = ith; col < nq * out->ne[2]; col += nth) {
        const float *q = static_cast<const float *>(out->src[0]->data) + (col % nq) * h;
        float score[GGML_MAX_SRC], inv[GGML_MAX_SRC], mx = -INFINITY, denom = 0;
        for (int b = 0; b < count; ++b) {
            const float *x = static_cast<const float *>(out->src[1 + b]->data) + (col / nq) * h;
            float sq = 0, dot = 0;
            for (int i = 0; i < h; ++i) {
                sq += x[i] * x[i];
                dot += x[i] * q[i];
            }
            inv[b] = 1.f / std::sqrt(sq / h + 1.e-6f);
            score[b] = dot * inv[b] / std::sqrt(float(h));
            mx = std::max(mx, score[b]);
        }
        for (int b = 0; b < count; ++b) {
            score[b] = std::exp(score[b] - mx);
            denom += score[b];
        }
        for (int i = 0; i < h; ++i) {
            float v = 0;
            for (int b = 0; b < count; ++b)
                v += score[b] / denom * inv[b] *
                     static_cast<const float *>(out->src[b + 1]->data)[(col / nq) * h + i];
            static_cast<float *>(out->data)[col * h + i] = v;
        }
    }
}
inline void inkling_conv_cpu(ggml_tensor *out, int ith, int nth, void *) {
    auto *x = static_cast<const float *>(out->src[1]->data);
    auto *w = static_cast<const float *>(out->src[2]->data);
    auto *dyn = out->src[3];
    const int channels = out->ne[0], span = out->src[1]->ne[0], t = span - 3;
    for (int i = ith; i < ggml_nelements(out); i += nth) {
        int c = i % channels, token = i / channels, offset = (token / t * channels + c) * span + token % t;
        float v = 0;
        for (int j = 0; j < 4; ++j)
            v += w[c * 4 + j] * x[offset + j];
        if (dyn) {
            auto *d = static_cast<const float *>(dyn->data) + token * dyn->ne[0] +
                      4 * (c / (channels / (dyn->ne[0] / 4)));
            for (int j = 0; j < 4; ++j)
                v += d[j] * x[offset + 3 - j];
        }
        static_cast<float *>(out->data)[i] =
            (static_cast<const float *>(out->src[0]->data)[i] + v) / std::sqrt(dyn ? 9.f : 5.f);
    }
}
inline void inkling_direct_conv_cpu(ggml_tensor *o, int ith, int nth, void *) {
    auto *cur = (const float *)o->src[0]->data, *past = (const float *)o->src[1]->data,
         *w = (const float *)o->src[2]->data;
    const auto *d = o->src[4];
    auto *store = (float *)o->src[3]->data;
    const int ctot = o->ne[0], seqs = o->src[1]->ne[2], length = o->ne[1] / seqs;
    for (int i = ith; i < ggml_nelements(o); i += nth) {
        int c = i % ctot, tok = i / ctot, t = tok % length, s = tok / length;
        const float *p = past + s * (o->src[1]->nb[2] / 4) + 3 * c;
        float taps[4], v = 0;
        for (int j = 0; j < 4; ++j) {
            int at = t + j - 3;
            taps[j] = at < 0 ? p[at + 3] : cur[(s * length + at) * ctot + c];
            v += w[4 * c + j] * taps[j];
        }
        if (d) {
            auto *a = (float *)d->data + tok * d->ne[0] + 4 * (c / (ctot / (d->ne[0] / 4)));
            for (int j = 0; j < 4; ++j)
                v += a[j] * taps[3 - j];
        }
        ((float *)o->data)[i] = (cur[i] + v) / std::sqrt(d ? 9.f : 5.f);
        if (t + 1 == length)
            for (int j = 0; j < 3; ++j)
                store[s * (o->src[3]->nb[2] / 4) + 3 * c + j] = taps[j + 1];
    }
}
inline void inkling_clip_cpu(ggml_tensor *o, int ith, int nth, void *u) {
    const float limit = __builtin_bit_cast(float, (uint32_t)(uintptr_t)u);
    const int width = o->ne[0];
    auto *s = o->src[1];
    auto *x = (float *)o->src[0]->data, *y = (float *)o->data;
    for (int r = ith; r < ggml_nrows(o); r += nth) {
        float ss = 0;
        for (int k = 0; k < width; ++k) {
            int i = r * width + k;
            float v = s ? x[i] * ((float *)s->data)[i % ggml_nelements(s)] : x[i];
            y[i] = v;
            ss += v * v;
        }
        float f = std::min(1.f, limit / (std::sqrt(ss) + 1.e-6f));
        for (int k = 0; k < width; ++k)
            y[r * width + k] *= f;
    }
}

// Bias indexed by the true distance recorded for each query and KV cell.
// Projected bias table is [distance, head, query]. Attention expects
// [key, query, head, stream] with the causal/sequence mask applied in fp32.
inline void inkling_mask_cpu(ggml_tensor *out, int ith, int nth, void *) {
    const auto *table = (const float *)out->src[0]->data;
    const auto *pos = (const int *)out->src[1]->data;
    const auto *mask = (const ggml_fp16_t *)out->src[2]->data;
    const int nk = out->ne[0], nq = out->ne[1], nh = out->ne[2], extent = out->src[0]->ne[0];
    for (int64_t i = ith; i < ggml_nelements(out); i += nth) {
        const int row = i/nk, t = row/(nq*nh)*nq + row%nq, h = row/nq%nh;
        const size_t cell = (size_t)t*nk + i%nk;
        ((ggml_fp16_t *)out->data)[i] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(mask[cell])
                                         + table[(t*nh+h)*extent + pos[cell]]);
    }
}
inline void inkling_relative_cpu(ggml_tensor *out, int ith, int nth, void *) {
    const float *table = (const float *)out->src[0]->data, *r = (const float *)out->src[1]->data,
                *sinks = (const float *)out->src[2]->data;
    const int *pos = (const int *)out->src[3]->data;
    const int nk = out->ne[0], nq = out->ne[1], nh = out->ne[2], extent = out->src[0]->ne[1];
    for (int i = ith; i < ggml_nelements(out); i += nth) {
        int k = i % nk, q = i / nk % nq, h = i / nk / nq % nh, t = i / nk / nq / nh * nq + q,
            d = pos[t * nk + k];
        float acc = 0;
        if (d < extent)
            for (int a = 0; a < 16; ++a)
                acc += table[d * 16 + a] * r[(t * nh + h) * 16 + a];
        ((float *)out->data)[i] = acc - sinks[t * nh + h];
    }
}
inline void inkling_controller_norm_cpu(ggml_tensor *out, int ith, int nth, void *) {
    const int h = out->ne[0] / 2;
    for (int row = ith; row < 2 * out->ne[1]; row += nth) {
        const float *x = (const float *)out->src[row % 2]->data + row / 2 * h;
        float sq = 0;
        for (int k = 0; k < h; ++k)
            sq += x[k] * x[k];
        float inv = 1.f / std::sqrt(sq / h + 1e-6f);
        for (int k = 0; k < h; ++k)
            ((float *)out->data)[row * h + k] = x[k] * inv;
    }
}

inline void inkling_situ_cpu(ggml_tensor *out, int ith, int nth, void *u) {
    const auto bits = (uintptr_t)u;
    const float beta = __builtin_bit_cast(float, (uint32_t)bits),
                lb = __builtin_bit_cast(float, (uint32_t)(bits >> 32));
    const int w = out->ne[0];
    for (int i = ith; i < ggml_nelements(out); i += nth) {
        const float *x = (const float *)out->src[0]->data + (i / w) * 2 * w + i % w;
        float a = beta * std::tanh(x[0] * (1.f / beta)) * (1.f / (1.f + std::exp(-x[0])));
        ((float *)out->data)[i] = a * (lb * std::tanh(x[w] * (1.f / lb)));
    }
}
inline void inkling_expert_sum_cpu(ggml_tensor *out, int ith, int nth, void *) {
    const float *src = (const float *)out->src[0]->data, *weights = (const float *)out->src[1]->data;
    const int w = out->ne[0], ne = out->src[0]->ne[1];
    for (int i = ith; i < ggml_nelements(out); i += nth) {
        int t = i / w, k = i % w;
        float sum = 0;
        for (int e = 0; e < ne; ++e)
            sum += src[(t * ne + e) * w + k] * weights[t * ne + e];
        ((float *)out->data)[i] = sum;
    }
}
