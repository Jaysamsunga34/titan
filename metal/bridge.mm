#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <vector>
struct Context {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    std::vector<id<MTLComputePipelineState>> pipelines;
    id<MTLBuffer> input,weights,workspace,output;
};
static id<MTLDevice> choose(){
    for(id<MTLDevice> d in MTLCopyAllDevices()) if(!d.isLowPower || d.hasUnifiedMemory)return d;
    return MTLCreateSystemDefaultDevice();
}
extern "C" int devices(){@autoreleasepool{return (int)MTLCopyAllDevices().count;}}
extern "C" Context* create(const char* text,int count,const void* weights,long nw,long nx,long ns,long ny){
 @autoreleasepool{
    auto dev=choose();
    if(!dev){fprintf(stderr,"No Metal device visible\n");return nullptr;}
    NSError* e=nil;
    MTLCompileOptions* opts=[MTLCompileOptions new];
    opts.mathMode=MTLMathModeSafe;
    auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:text] options:opts error:&e];
    if(!lib){NSLog(@"%@",e);return nullptr;}
    Context* p=new Context();
    p->device=dev;p->queue=[dev newCommandQueue];
    p->input=[dev newBufferWithLength:nx options:MTLResourceStorageModeShared];
    p->weights=[dev newBufferWithBytes:weights length:nw options:MTLResourceStorageModeShared];
    p->workspace=[dev newBufferWithLength:ns options:MTLResourceStorageModeShared];
    p->output=[dev newBufferWithLength:ny options:MTLResourceStorageModeShared];
    if(!p->queue||!p->input||!p->weights||!p->workspace||!p->output){delete p;return nullptr;}
    for(int i=0;i<count;i++){
        auto fn=[lib newFunctionWithName:[NSString stringWithFormat:@"stage%d",i]];
        if(!fn){delete p;return nullptr;}
        auto pipe=[dev newComputePipelineStateWithFunction:fn error:&e];
        if(!pipe || pipe.maxTotalThreadsPerThreadgroup<256){NSLog(@"%@",e);delete p;return nullptr;}
        p->pipelines.push_back(pipe);
    }
    return p;
 }}
extern "C" double execute(Context*p,const float*x,float*y,const unsigned* sizes){
 @autoreleasepool{
    memcpy(p->input.contents,x,p->input.length);
    auto cmd=[p->queue commandBuffer];
    int i=0;
    for(auto pipe:p->pipelines){
        auto enc=[cmd computeCommandEncoder];
        if(!enc)return -1;
        [enc setComputePipelineState:pipe];
        [enc setBuffer:p->input offset:0 atIndex:0];
        [enc setBuffer:p->weights offset:0 atIndex:1];
        [enc setBuffer:p->workspace offset:0 atIndex:2];
        [enc setBuffer:p->output offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((sizes[i]+15)/16,(sizes[i+1]+15)/16,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
        [enc endEncoding];i+=2;
    }
    [cmd commit];[cmd waitUntilCompleted];
    if(cmd.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cmd.error);return -1;}
    memcpy(y,p->output.contents,p->output.length);
    return (cmd.GPUEndTime-cmd.GPUStartTime)*1e6;
 }}
extern "C" void release_context(Context*p){delete p;}
