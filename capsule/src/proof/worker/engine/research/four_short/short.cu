template<int MT, bool STACK, int G>
void project_short(const __nv_bfloat16* x, const uint8_t* packed, __nv_bfloat16* out,
                   cudaStream_t stream, int n, int k, int m) {
  static_assert(!STACK || MT == 1);
  constexpr int cols = 8*MT;
  launch_pdl(tall<kBF16X,MT,G,STACK,__nv_bfloat16>,dim3(n/cols),dim3(512),
             16*16*cols*sizeof(float),stream,true,x,m,packed,n,k,out,1,16);
}

template<int G>
int choose_short(const __nv_bfloat16* x,const uint8_t* w,__nv_bfloat16* y,
                 cudaStream_t st,int n,int k,int m,int stack) {
  if (n==8600 && k==2304) {
    if (stack) project_short<1,true,G>(x,w,y,st,n,k,m);
    else project_short<1,false,G>(x,w,y,st,n,k,m);
  } else if (!stack && n==2304 && k==3072) {
    project_short<2,false,G>(x,w,y,st,n,k,m);
  } else return -2;
  return int(cudaPeekAtLastError());
}
}
}

extern "C" int run_short(const __nv_bfloat16* x, const uint8_t* w, __nv_bfloat16* y,
                        cudaStream_t st,int n,int k,int m,int stack,int groups) {
  if (!x || !w || !y || (m!=4 && m!=8 && m!=12 && m!=16) || (stack!=0 && stack!=1)) return -1;
  if (groups==1) return dsk::choose_short<1>(x,w,y,st,n,k,m,stack);
  if (groups==2) return dsk::choose_short<2>(x,w,y,st,n,k,m,stack);
  return -3;
}
