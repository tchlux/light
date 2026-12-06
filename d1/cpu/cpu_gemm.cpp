#include <algorithm>
#include <cstdint>
#include <immintrin.h>

namespace {
inline __m256 decode(const uint16_t *w) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w))), 16));
}
inline __m128i round_bf16(__m256 value) {
    auto bits = _mm256_castps_si256(value);
    auto odd = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    auto rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(32767), odd)), 16);
    return _mm_packus_epi32(_mm256_castsi256_si128(rounded), _mm256_extracti128_si256(rounded, 1));
}

// Six rows share each pair of AVX2 weight vectors. Keep accumulators in
// registers through the inner product, then round the result once to BF16.
template<int Rows>
void tile(const float *x, const uint16_t *w, uint16_t *y, int inner, int cols) {
    __m256 low[Rows], high[Rows];
    for (int r = 0; r < Rows; ++r)
        low[r] = high[r] = _mm256_setzero_ps();
    for (int k = 0; k < inner; ++k) {
        auto a = decode(w + k * 16), b = decode(w + k * 16 + 8);
        for (int r = 0; r < Rows; ++r) {
            auto input = _mm256_broadcast_ss(x + r * inner + k);
            low[r] = _mm256_fmadd_ps(input, a, low[r]);
            high[r] = _mm256_fmadd_ps(input, b, high[r]);
        }
    }
    for (int r = 0; r < Rows; ++r) {
        _mm_storeu_si128(reinterpret_cast<__m128i *>(y + r * cols), round_bf16(low[r]));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(y + r * cols + 8), round_bf16(high[r]));
    }
}
}

extern "C" void cpu_gemm(const float *x, const uint16_t *weights, uint16_t *y,
                         int rows, int inner, int cols, int threads) {
    const int blocks = cols / 16;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int block = 0; block < blocks; ++block) {
        auto w = weights + static_cast<size_t>(block) * inner * 16;
        auto out = y + block * 16;
        int r = 0;
        for (; r + 6 <= rows; r += 6)
            tile<6>(x + r * inner, w, out + r * cols, inner, cols);
        for (; r < rows; ++r)
            tile<1>(x + r * inner, w, out + r * cols, inner, cols);
    }
}
