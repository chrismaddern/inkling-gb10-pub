// Temporary specialization of the authenticated Pico kernel, MIT, Andy Shu.
// The original license and source remain in the read-only runtime package.
#include <cuda_runtime.h>
#include "kernels/gemv16.cu"

namespace dsk {
namespace {
// INSERT GROUP

template<int MT, bool STACK, class Out>
void project(const __nv_bfloat16* x, const uint8_t* packed, Out* out,
             cudaStream_t stream, int n, int k, int m) {
  static_assert(!STACK || MT == 1);
  constexpr int cols = 8*MT;
  launch_pdl(tall<kBF16X,MT,2,STACK,Out>, dim3(n/cols), dim3(512),
             16*16*cols*sizeof(float),stream,true,x,m,packed,n,k,out,1,16);
}
}
}

extern "C" int run_tall(const __nv_bfloat16* x, const uint8_t* w, void* y,
                        cudaStream_t st, int n, int k, int m, int stack) {
  if (!x || !w || !y || (m!=24 && m!=32) || (stack!=0 && stack!=1)) return -1;
  auto* b = static_cast<__nv_bfloat16*>(y);
  if (n==8600 && k==2304) {
    if (stack) dsk::project<1,true>(x,w,b,st,n,k,m);
    else dsk::project<1,false>(x,w,b,st,n,k,m);
  } else if (!stack && n==2304 && k==3072) {
    dsk::project<2,false>(x,w,b,st,n,k,m);
  } else if (!stack && n==201024 && k==2304) {
    dsk::project<2,false>(x,w,static_cast<float*>(y),st,n,k,m);
  } else return -2;
  return int(cudaPeekAtLastError());
}
