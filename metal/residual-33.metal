#include <metal_stdlib>
using namespace metal;
kernel void stage0(device const float* x [[buffer(0)]],device const float* weights [[buffer(1)]],
 device float* scratch [[buffer(2)]],device float* out [[buffer(3)]],
 uint2 gid [[thread_position_in_grid]],uint2 localid [[thread_position_in_threadgroup]]){
 uint row=gid.y,col=gid.x,idx=row*113+col;
 bool valid=row<33 && col<113;
threadgroup float A[16][16],B[16][16];
 float acc=0;
 for(uint base=0;base<73;base+=16){
  uint ak=base+localid.x,bk=base+localid.y;
  A[localid.y][localid.x]=(row<33 && ak<73)?x[row*73+ak]:0.0f;
  B[localid.y][localid.x]=(col<113 && bk<73)?(weights+0)[col*73+bk]:0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint p=0;p<16;p++)acc+=A[localid.y][p]*B[p][localid.x];
  threadgroup_barrier(mem_flags::mem_threadgroup);
 }
 if(valid){float z=acc+(weights+8249)[col]; (scratch+0)[idx]=max(z,0.0f);}
}
kernel void stage1(device const float* x [[buffer(0)]],device const float* weights [[buffer(1)]],
 device float* scratch [[buffer(2)]],device float* out [[buffer(3)]],
 uint2 gid [[thread_position_in_grid]],uint2 localid [[thread_position_in_threadgroup]]){
 uint row=gid.y,col=gid.x,idx=row*73+col;
 bool valid=row<33 && col<73;
threadgroup float A[16][16],B[16][16];
 float acc=0;
 for(uint base=0;base<113;base+=16){
  uint ak=base+localid.x,bk=base+localid.y;
  A[localid.y][localid.x]=(row<33 && ak<113)?(scratch+0)[row*113+ak]:0.0f;
  B[localid.y][localid.x]=(col<73 && bk<113)?(weights+8362)[col*113+bk]:0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint p=0;p<16;p++)acc+=A[localid.y][p]*B[p][localid.x];
  threadgroup_barrier(mem_flags::mem_threadgroup);
 }
 if(valid){float z=acc+(weights+16611)[col]; (scratch+3744)[idx]=z;}
}
kernel void stage2(device const float* x [[buffer(0)]],device const float* weights [[buffer(1)]],
 device float* scratch [[buffer(2)]],device float* out [[buffer(3)]],
 uint2 gid [[thread_position_in_grid]],uint2 localid [[thread_position_in_threadgroup]]){
 uint row=gid.y,col=gid.x,idx=row*73+col;
 bool valid=row<33 && col<73;
if(valid) (scratch+0)[idx]=(scratch+3744)[idx]+x[idx%2409];
}
kernel void stage3(device const float* x [[buffer(0)]],device const float* weights [[buffer(1)]],
 device float* scratch [[buffer(2)]],device float* out [[buffer(3)]],
 uint2 gid [[thread_position_in_grid]],uint2 localid [[thread_position_in_threadgroup]]){
 uint row=gid.y,col=gid.x,idx=row*73+col;
 bool valid=row<33 && col<73;
if(valid) out[idx]=(scratch+0)[idx];
}