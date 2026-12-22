#include <metal_stdlib>
using namespace metal;
kernel void stage0(device const float* x [[buffer(0)]],device const float* weights [[buffer(1)]],
 device float* scratch [[buffer(2)]],device float* out [[buffer(3)]],
 uint2 gid [[thread_position_in_grid]],uint2 localid [[thread_position_in_threadgroup]]){
 uint row=gid.y,col=gid.x,idx=row*512+col;
 bool valid=row<512 && col<512;
threadgroup float A[16][16],B[16][16];
 float acc=0;
 for(uint base=0;base<512;base+=16){
  uint ak=base+localid.x,bk=base+localid.y;
  A[localid.y][localid.x]=(row<512 && ak<512)?x[row*512+ak]:0.0f;
  B[localid.y][localid.x]=(col<512 && bk<512)?(weights+0)[col*512+bk]:0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint p=0;p<16;p++)acc+=A[localid.y][p]*B[p][localid.x];
  threadgroup_barrier(mem_flags::mem_threadgroup);
 }
 if(valid){float z=acc+(weights+262144)[col]; (scratch+0)[idx]=max(z,0.0f);}
}
kernel void stage1(device const float* x [[buffer(0)]],device const float* weights [[buffer(1)]],
 device float* scratch [[buffer(2)]],device float* out [[buffer(3)]],
 uint2 gid [[thread_position_in_grid]],uint2 localid [[thread_position_in_threadgroup]]){
 uint row=gid.y,col=gid.x,idx=row*512+col;
 bool valid=row<512 && col<512;
threadgroup float A[16][16],B[16][16];
 float acc=0;
 for(uint base=0;base<512;base+=16){
  uint ak=base+localid.x,bk=base+localid.y;
  A[localid.y][localid.x]=(row<512 && ak<512)?(scratch+0)[row*512+ak]:0.0f;
  B[localid.y][localid.x]=(col<512 && bk<512)?(weights+262656)[col*512+bk]:0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint p=0;p<16;p++)acc+=A[localid.y][p]*B[p][localid.x];
  threadgroup_barrier(mem_flags::mem_threadgroup);
 }
 if(valid){float z=acc+(weights+524800)[col]; (scratch+262144)[idx]=z;}
}
kernel void stage2(device const float* x [[buffer(0)]],device const float* weights [[buffer(1)]],
 device float* scratch [[buffer(2)]],device float* out [[buffer(3)]],
 uint2 gid [[thread_position_in_grid]],uint2 localid [[thread_position_in_threadgroup]]){
 uint row=gid.y,col=gid.x,idx=row*512+col;
 bool valid=row<512 && col<512;
if(valid) (scratch+0)[idx]=(scratch+262144)[idx]+x[idx%262144];
}
kernel void stage3(device const float* x [[buffer(0)]],device const float* weights [[buffer(1)]],
 device float* scratch [[buffer(2)]],device float* out [[buffer(3)]],
 uint2 gid [[thread_position_in_grid]],uint2 localid [[thread_position_in_threadgroup]]){
 uint row=gid.y,col=gid.x,idx=row*512+col;
 bool valid=row<512 && col<512;
if(valid) out[idx]=(scratch+0)[idx];
}