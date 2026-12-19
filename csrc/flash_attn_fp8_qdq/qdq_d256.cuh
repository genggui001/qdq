#pragma once
#include <cuda_runtime.h>
#include <cfloat>

// Basic D256 attention keeps the running max and history in unscaled QK
// units. Subtract first so nearly equal scores keep their low bits at
// E4M3 rounding boundaries. LSE and normalized probabilities use log2 units.
namespace qdq_d256 {
__device__ __forceinline__ float log2_scale(float alpha) {
    // Positive descales may multiply to zero. Keep masked -inf intact.
    // |QK| <= 256 * 448^2, so this floor cannot change exp2 at FP32 precision.
    return fmaxf(FLT_MIN, __fmul_rn(alpha, 1.4426950408889634f));
}
// Add no bias to the exponent: near zero, adding 8 loses significant
// bits. Scaling the result by the power of two is exact for normal values.
__device__ __forceinline__ float weight(float dot, float safe_max, float scale) {
    float x = __fmul_rn(__fsub_rn(dot, safe_max), scale);
    float p;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(p) : "f"(x));
    return __fmul_rn(p, 256.f);
}
}  // namespace qdq_d256
