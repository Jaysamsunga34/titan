#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <vector>
#include <chrono>
#include <cmath>
int main(){@autoreleasepool{
 id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
 if(!dev){fprintf(stderr,"Metal device unavailable\n");return 2;}
 NSString* src=@"#include <metal_stdlib>\nusing namespace metal;\n"
 @"kernel void fused(device const float* x,device const float* w,device const float* b,device float* y,uint2 id [[thread_position_in_grid]]){"
 @"float v=0;for(uint p=0;p<128;p++)v+=x[id.y*128+p]*w[id.x*128+p];y[id.y*256+id.x]=max(0.f,v+b[id.x]);}";
 NSError* err=nil;
 auto lib=[dev newLibraryWithSource:src options:nil error:&err];
 if(!lib){NSLog(@"%@",err);return 3;}
 auto pipe=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fused"] error:&err];
 if(!pipe){NSLog(@"%@",err);return 4;}
 auto q=[dev newCommandQueue];
 id<MTLBuffer> buf[4];
 int sizes[]={64*128,256*128,256,64*256};
 for(int a=0;a<4;a++){
   buf[a]=[dev newBufferWithLength:sizes[a]*4 options:MTLResourceStorageModeShared];
   for(int i=0;i<sizes[a];i++)((float*)buf[a].contents)[i]=((i*17+a)%101-50)/128.f;
 }
 std::vector<double> wall,gpu;
 for(int r=0;r<110;r++){@autoreleasepool{
   auto start=std::chrono::steady_clock::now();
   auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];
   [enc setComputePipelineState:pipe];
   for(int i=0;i<4;i++)[enc setBuffer:buf[i] offset:0 atIndex:i];
   [enc dispatchThreads:MTLSizeMake(256,64,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];
   [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
   if(cmd.status!=MTLCommandBufferStatusCompleted)return 5;
   if(r>=10){
      wall.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count());
      gpu.push_back((cmd.GPUEndTime-cmd.GPUStartTime)*1e6);
   }
 }}
 double worst=0;
 for(int i=0;i<64;i++)for(int j=0;j<256;j++){
   float z=0;
   for(int p=0;p<128;p++)z+=((float*)buf[0].contents)[128*i+p]*((float*)buf[1].contents)[128*j+p];
   float v=((float*)buf[3].contents)[256*i+j];
   if(!std::isfinite(v))return 6;
   worst=std::max(worst,(double)fabsf(v-std::max(0.f,z+((float*)buf[2].contents)[j])));
 }
 std::sort(wall.begin(),wall.end());std::sort(gpu.begin(),gpu.end());
 printf("Device %s, 100 samples, median dispatch through sync %.3f us, GPU %.3f us, max error %g\n",dev.name.UTF8String,wall[50],gpu[50],worst);
 return worst>1e-5;
}}
