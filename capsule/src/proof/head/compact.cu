// Stage one and bit-exact BF16X bodies from the two pinned sources in
// research/head. No change to the full target, kernel summation or tie order.
#include <cuda_runtime.h>
#include "kernels/gemv16.cu"
#include "affq4_sm121.cuh"

namespace compact {
namespace af = sparkles::sm121::lm_head_exact_stoch;
using sparkles::sm121::lm_head_q2::Bf16WeightView;
constexpr unsigned H = 2304, V = 201024, VALID = 200058, CAP = 256, MAX = 16;

extern "C" size_t ink_work_bytes() { return af::workspace_bytes(MAX,CAP,V,H); }
extern "C" int ink_pack(const __nv_bfloat16* w, uint32_t* q, __half2* m,
                         float* err, float* maxw, cudaStream_t stream) {
    af::Q4Block64Weights table{q,m,err,maxw,V,H};
    return af::build_q4_from_bf16(Bf16WeightView{w,V,H},table,stream);
}

template<int T, int A>
__global__ void decide(const float* upper, const float* seed, const uint64_t* top,
                       const uint32_t* flags, const float* scale, const float* err,
                       const uint32_t* maxw, uint8_t* keep, float* y, int force) {
    unsigned v = blockIdx.x * blockDim.x + threadIdx.x;
    bool active = force;
    const float maxnorm = __uint_as_float(*maxw ^ 0x80000000u);
    #pragma unroll
    for (int i = 0; i < T; i++) {
        const int j = i * V + v;
        const float hi = upper[j], lo = seed[i];
        const float extra = 0.125f + 0.001f * scale[i] * (maxnorm + err[v]);
        active |= flags[i] || !isfinite(hi) || !(fabsf(lo) < 80.0f)
               || !(extra >= 0.125f) || !(hi < lo - extra)
               || v == ~uint32_t(top[i]);
        y[j] = -INFINITY;
    }
    const unsigned yes = __ballot_sync(0xffffffffu, active);
    if (!(v & (A-1))) keep[v/A] = ((yes >> (v%32)) & ((1u<<A)-1)) != 0;
}

template<int T, int A>
__global__ void __launch_bounds__(512,1) survivors(
    const uint8_t* mask, const __nv_bfloat16* x, const uint8_t* packed, float* out) {
    if (!mask[blockIdx.x]) return;
    constexpr int RB = T <= 8 ? dsk::kLowRows : dsk::kMaxRows;
    dsk::gemv16_body<dsk::kBF16X,A/8,false,false,RB>(
        x,T,packed,nullptr,V,H,V,out,nullptr,nullptr,nullptr,1,16,dsk::NormIn{});
}

template<int T, int A>
int submit(const af::ExactStochWorkspace& ws, const float* err, const uint32_t* maxw,
           const float* seed, uint8_t* mask, const __nv_bfloat16* x, const uint8_t* pack,
           float* out, cudaStream_t stream, int force) {
    static_assert(V % 192 == 0 && V % A == 0);
    decide<T,A><<<V/192,192,0,stream>>>(ws.ub_logits, seed, ws.seed_max_u64,
        ws.fallback_flags, ws.x_l2_eff, err, maxw, mask, out, force);
    constexpr unsigned mem = 16 * (T<=8 ? 8 : 16) * A * sizeof(float);
    survivors<T,A><<<V/A,512,mem,stream>>>(mask,x,pack,out);
    return cudaPeekAtLastError();
}

extern "C" int ink_launch(const __nv_bfloat16* x, const __nv_bfloat16* w,
                           const uint8_t* packed, uint32_t* q, __half2* m,
                           float* err, uint32_t* maxw, void* buf, const int32_t* mode,
                           float* seed, uint8_t* keep, float* out, cudaStream_t stream,
                           int force, int t, int a) {
    if ((t != 4 && t != 8 && t != 16) || (a != 8 && a != 16)) return -2;
    af::ExactStochWorkspace ws;
    if (!ws.bind(buf, ink_work_bytes(), MAX, CAP, V,H)) return -1;
    af::Q4Block64Weights table{q,m,err,reinterpret_cast<float*>(maxw),V,H};
    auto status = af::launch_inkling_affq4_tp_stage1(
        table, Bf16WeightView{w,V,H}, x, mode, t,VALID,V,ws,seed,stream);
    if (status != cudaSuccess) return status;
    #define ARM(W,A) if (t==W && a==A) return submit<W,A>(ws,err,maxw,seed,keep,x,packed,out,stream,force)
    ARM(4,8);
    ARM(4,16);
    ARM(8,8);
    ARM(8,16);
    ARM(16,8);
    ARM(16,16);
    #undef ARM
    return -3;
}
} // namespace compact
