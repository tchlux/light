#ifndef LIGHT_EXECUTOR_FFN_PROBE_H
#define LIGHT_EXECUTOR_FFN_PROBE_H
#include "light_executor.h"
// Available only in the capture tool's separately compiled executor object.
// Phase 0 observes input residual and post-norm input; phase 1 observes the
// completed tail residual. All pointers are on the current device stream.
#ifdef __cplusplus
extern "C" {
#endif
typedef light_status (*light_executor_ffn_probe)(void *user, uint32_t layer,
    uint32_t rows, int phase, const float *device_residual,
    const float *device_normalized);
void light_executor_set_ffn_probe(light_executor_ffn_probe callback, void *user);
#ifdef __cplusplus
}
#endif
#endif
