"""Independent expert-local M16 fragments. 32 rows share the original scale slab."""
from hashlib import sha256
GATE='b6dd6024e20fd756b251759b810d8730b4d9044061c5d1867f77df7cfdf292db'
CRIMP='e6b8e59da2d55e03949dcbb0292917251273ac1f01040f30927b6eda48b409c1'
SECTOR='faeb7ce02c0d3a700a28308e1b1ef167729ac75b4855149e33a24f3a1659efec'


def one(s,a,b):
    if not a or s.count(a)!=1:
        raise ValueError('unrecognized fragment source '+a[:44])
    return s.replace(a,b)


def digest(src):
    return sha256(src.encode()).hexdigest()


def grouped(src):
    pin=digest(src)
    if pin not in (GATE,CRIMP):
        raise ValueError('wrong generated GEMM')
    cols=128 if pin==GATE else 64
    src=one(src,'        self.tile_m = tile_m',
            '''        self.pieces = 2 if tile_m == 32 else 1
        self.tile_m = 16 if tile_m == 32 else tile_m''')
    src=one(src,'bx, expert, _ = cute.arch.block_idx()', 'bx, expert, piece = cute.arch.block_idx()')
    src=one(src,'if m > 0 and m <= self.tile_m:',
            'if m > piece * self.tile_m and m <= self.pieces * self.tile_m:')
    # Preserve m0 in all swizzled loads and stores. Row 16 stays local row 16.
    src=one(src,'        m0 = 0','''        m0 = 0
        if cutlass.const_expr(self.pieces == 2):
            _, _, piece = cute.arch.block_idx()
            m0 = piece * self.tile_m''')
    src=one(src,f'grid=(self.n // {cols}, 128, 1),',f'grid=(self.n // {cols}, 128, self.pieces),')
    compile(src,'<expert>','exec')
    return src


def sector(src):
    if digest(src)!=SECTOR:
        raise ValueError('wrong Sector')
    src=one(src,'int n,Tile* wt,uint4 (*bank)[288])','int n,Tile* wt,uint4 (*bank)[288],int origin=0)')
    src=one(src,'int slab=(first+127*e)/128;', 'int slab=(first-origin+127*e)/128;')
    src=one(src,'(slab*18+j)*128+4*r','(slab*18+j)*128+4*(origin+r)')
    src=one(src,'extern "C" int sector(','''__global__ void span32(Args a) {
    int e=blockIdx.y, first=a.ptr[e], n=a.ptr[e+1]-first;
    int origin=16*blockIdx.z;
    if(n<=origin || n>32) return;
    n=min(n-origin,16);
    __shared__ Tile wt[2];
    __shared__ uint4 bank[2][288];
    if(n<=8)compute<1,true>(a,e,first+origin,n,wt,bank,origin);
    else compute<2,true>(a,e,first+origin,n,wt,bank,origin);
}

extern "C" int sector(''')
    src=one(src,'const void *op=mode?', 'const void *op=mode==2?(const void*)span32:mode?')
    src=one(src,'if(mode==1) active','if(mode==1 || mode==2) active')
    src=one(src,'dim3(18,128,1)','dim3(18,128,mode==2?2:1)')
    return src
