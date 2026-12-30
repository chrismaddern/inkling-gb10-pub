// K1152, N2304. One CTA covers 128 outputs for one expert.
// One physical 64-byte row per K. Four 16-byte transfers share a predicate.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
using U=unsigned;
using BF=__nv_bfloat16;
#define D __device__ __forceinline__
struct Args {
    const U *a,*v,*sx,*sw;
    const float *alpha;
    BF *out;
    const int *ptr;
    U *mask;
};
struct Acc {float x,y,z,w;};
struct Tile {uint4 row[128][4];};
constexpr int P=2304*12+64;

__global__ void active(Args a){
    int e=blockIdx.x, t=threadIdx.x, lo=a.ptr[e], hi=a.ptr[e+1];
    U bits=0;
    for(int r=lo;r<hi;r++) bits|=a.a[r*144+t];
    a.mask[e*144+t]=bits&0x77777777u;
}

D void copy(uint4 *dst,const uint4 *src,int n){
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"
        ::"r"((U)__cvta_generic_to_shared(dst)),"l"(src),"r"(n):"memory");
}
D void streamcopy(uint4 *dst,const uint4 *src,int n){
    asm volatile("{ .reg .b64 weight_hint; createpolicy.fractional.L2::evict_first.b64 weight_hint, 1.0; cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2, weight_hint; }"
        ::"r"((U)__cvta_generic_to_shared(dst)),"l"(src),"r"(n):"memory");
}
D void commit(){asm volatile("cp.async.commit_group;":::"memory");}

template<bool Skip>
D void fill(Tile& sm,const uint4* base,const U* bits,int j){
    const int thread=threadIdx.x;
    int h=thread>>2, w=thread&3;
    // Physical k0..31 = 0,2,8,10,...,4,6,...,1,3,...,5,7,...
    int s=4*((h/16)+4*((h/8)%2)+2*(h%2));
    #pragma unroll
    for(int i=0;i<4;i++){
        int x=32*i+h;
        int n=16;
        if constexpr(Skip){
            if(((bits[j*16+4*i+(h/2)%4]>>s)&7)==0)n=0;
        }
        streamcopy(&sm.row[x][w^((h/2)%4)],base+512*j+x*4+w,n);
    }
}

D uint4 trans(const uint4 *src){
    uint4 r;
    asm("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3},[%4];"
        :"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w)
        :"r"((U)__cvta_generic_to_shared(src)):"memory");
    return r;
}

// One lane receives rows g,g+8,g+16,g+24 for its 8 consecutive K.
D uint4 unpack(uint4 r){
    U a=__byte_perm(r.x,r.y,0x6420), b=__byte_perm(r.z,r.w,0x6420);
    U c=__byte_perm(r.x,r.y,0x7531), d=__byte_perm(r.z,r.w,0x7531);
    constexpr U lo=0x0f0f0f0fu,hi=~lo;
    return make_uint4((a&lo)|((b<<4)&hi),((a>>4)&lo)|(b&hi),
                      (c&lo)|((d<<4)&hi),((c>>4)&lo)|(d&hi));
}

D void dot(Acc &d,U x,U y,U z,U w,U b0,U b1,U sa,U sb){
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},"
        "%10,{0,0},%11,{0,0};"
        :"+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w)
        :"r"(x),"r"(y),"r"(z),"r"(w),"r"(b0),"r"(b1),"r"(sa),"r"(sb));
}

D U scale(const U* sw,int bias,int j,int row){
    if(bias<0)return sw[64*j+row];
    int k=(j*5)>>3,r=(j*5)&7;
    U v=sw[k*64+row]>>r;
    if(r>3){
        v&=0x01010101u*(255u>>r);
        v|=(sw[(k+1)*64+row] & (0x01010101u*(31u>>(8-r))))<<(8-r);
    }
    return (v&0x1f1f1f1fu)+U(bias);
}

template<int M,bool Skip>
D void compute(Args a,int e,int first,int n,Tile* wt,uint4 (*bank)[288],int origin=0){
    int slab=(first-origin+127*e)/128;
    int bx=blockIdx.x,t=threadIdx.x,w=t>>5,l=t&31,g=l/4,p=l&3;
    const uint4* base=reinterpret_cast<const uint4*>(a.v)+(e*18+bx)*1152*4;
    const U* bits=a.mask+144*e;
    const U* packed=a.sw+P*e;
    fill<Skip>(wt[0],base,bits,0);
    #pragma unroll
    for(int h=0;h<2;h++){
        int index=2*bx+h;
        int b=(int)packed[2304*12+index];
        auto src=reinterpret_cast<const uint4*>(packed+(b<0?-b:index*12*64));
        for(int i=t;i<(b<0?288:192);i+=128)
            copy(&bank[h][i],src+i,16);
    }
    commit();
    int bias=(int)packed[2304*12+2*bx+w/2];
    const U* sw=reinterpret_cast<const U*>(bank[w/2]);
    int sf=(w%2)*32+g+(l%2)*8;
    int rank=w^((l/2)%4);
    Acc acc[M][2]={};
    #pragma unroll 1
    for(int i=0;i<9;i++){
        if(i<8){
            fill<Skip>(wt[1-(i&1)],base,bits,i+1);
            commit();
            asm volatile("cp.async.wait_group 1;":::"memory");
        }else asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        #pragma unroll
        for(int h=0;h<2;h++){
            int j=2*i+h;
            auto &buf=wt[i&1];
            uint4 x=unpack(trans(&buf.row[h*64+l][rank]));
            uint4 y=unpack(trans(&buf.row[h*64+32+l][rank]));
            U s0=scale(sw,bias,j,sf),s1=scale(sw,bias,j,sf+16);
            #pragma unroll
            for(int m=0;m<M;m++){
                int r=m*8+g<n?m*8+g:0;
                auto b=a.a+(first+r)*144+j*8+p;
                U s=a.sx[(slab*18+j)*128+4*(origin+r)];
                dot(acc[m][0],x.x,x.y,y.x,y.y,b[0],b[4],s0,s);
                dot(acc[m][1],x.z,x.w,y.z,y.w,b[0],b[4],s1,s);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int m=0;m<M;m++){
        int r=8*m+2*p;
        #pragma unroll
        for(int u=0;u<2;u++){
            auto &c=acc[m][u];
            // Keep the K512 control's six zero atoms.
            #pragma unroll
            for(int z=0;z<6;z++)dot(c,0,0,0,0,0,0,0,0);
            int o=(first+r)*2304+bx*128+w*32+16*u+g;
            float f=a.alpha[0];
            if(r<n){
                a.out[o]=__float2bfloat16_rn(__fmul_rn(c.x,f));
                a.out[o+8]=__float2bfloat16_rn(__fmul_rn(c.z,f));
            }
            if(r+1<n){
                a.out[o+2304]=__float2bfloat16_rn(__fmul_rn(c.y,f));
                a.out[o+2312]=__float2bfloat16_rn(__fmul_rn(c.w,f));
            }
        }
    }
}

template<bool Skip>
__global__ void project(Args a){
    int e=blockIdx.y,first=a.ptr[e],n=a.ptr[e+1]-first;
    if(!n||n>16)return;
    __shared__ Tile wt[2];
    __shared__ uint4 bank[2][288];
    if(n<=8)compute<1,Skip>(a,e,first,n,wt,bank);
    else compute<2,Skip>(a,e,first,n,wt,bank);
}

__global__ void span32(Args a) {
    int e=blockIdx.y, first=a.ptr[e], n=a.ptr[e+1]-first;
    int origin=16*blockIdx.z;
    if(n<=origin || n>32) return;
    n=min(n-origin,16);
    __shared__ Tile wt[2];
    __shared__ uint4 bank[2][288];
    if(n<=8)compute<1,true>(a,e,first+origin,n,wt,bank,origin);
    else compute<2,true>(a,e,first+origin,n,wt,bank,origin);
}

extern "C" int sector(int mode,int *stats,Args a,cudaStream_t stream){
    const void *op=mode==2?(const void*)span32:mode?(const void*)project<true>:(const void*)project<false>;
    if(stats){
        cudaFuncAttributes x{};
        auto err=cudaFuncGetAttributes(&x,op);
        if(err)return err;
        stats[0]=x.numRegs; stats[1]=x.localSizeBytes; stats[2]=x.sharedSizeBytes;
        return cudaOccupancyMaxActiveBlocksPerMultiprocessor(stats+3,op,128,0);
    }
    if(mode==1 || mode==2) active<<<128,144,0,stream>>>(a);
    void *args[]={&a};
    return cudaLaunchKernel(op,dim3(18,128,mode==2?2:1),dim3(128),args,0,stream);
}
