#pragma once

#ifdef STRATA_USE_HIP
#include <hip/hip_runtime.h>

namespace ik2 {
using WmmaHalf16 = _Float16 __attribute__((ext_vector_type(16)));
using WmmaFloat8 = float __attribute__((ext_vector_type(8)));

// Keep the gfx11 contract throughout the kernels: duplicated A/B fragments,
// accumulator element i in lane group g represents row 2*i + g.
__device__ __forceinline__ WmmaFloat8 wmma_f16(WmmaHalf16 a, WmmaHalf16 b, WmmaFloat8 acc) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Words = unsigned __attribute__((ext_vector_type(4)));
    const int lane = __lane_id();
    // gfx12 takes consecutive K halves and returns consecutive rows 8*g+i.
    // Permute A's rows instead of exchanging C and D on every iteration.
    const int row = lane & 15;
    const int src = 2 * (row & 7) + (row >> 3);
    Half8 x = lane < 16 ? a.lo : a.hi;
    Half8 y = lane < 16 ? b.lo : b.hi;
    Words packed = __builtin_bit_cast(Words, x);
#pragma unroll
    for (int i = 0; i < 4; ++i) packed[i] = __shfl(packed[i], src, 16);
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(Half8, packed), y, acc);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
#endif
}
} // namespace ik2
#endif
