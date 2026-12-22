#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <cstring>
struct Dense {
    id<MTLCommandQueue> queue;
    MPSMatrix *x,*hidden,*out,*w1,*w2;
    id<MTLBuffer> b1,b2;
    MPSMatrixMultiplication *first,*second;
    id<MTLComputePipelineState> epilogue;
};
extern "C" void destroy(Dense *p){delete p;}
extern "C" Dense *prepare(unsigned m,unsigned k,unsigned n,const float *w1,const float *b1,const float *w2,const float *b2){
 @autoreleasepool {
    auto dev=MTLCreateSystemDefaultDevice();
    if(!dev || !MPSSupportsMTLDevice(dev))return nullptr;
    auto p=new Dense();
    p->queue=[dev newCommandQueue];
    auto buffer=[&](size_t len,const float *data){
        return data ? [dev newBufferWithBytes:data length:len options:MTLResourceStorageModeShared] :
                      [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
    };
    auto matrix=[&](size_t rows,size_t cols,const float *data)->MPSMatrix*{
        auto b=buffer(4*rows*cols,data);
        if(!b)return nil;
        auto desc=[MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols rowBytes:4*cols dataType:MPSDataTypeFloat32];
        return [[MPSMatrix alloc] initWithBuffer:b descriptor:desc];
    };
    auto gemm=[&](size_t inner,size_t width){
        return [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:m resultColumns:width interiorColumns:inner alpha:1 beta:0];
    };
    p->x=matrix(m,k,nullptr);p->hidden=matrix(m,n,nullptr);
    p->w1=matrix(n,k,w1);p->b1=buffer(n*4,b1);p->first=gemm(k,n);
    if(w2){
        p->out=matrix(m,k,nullptr);p->w2=matrix(k,n,w2);p->b2=buffer(k*4,b2);p->second=gemm(n,k);
    }else p->out=p->hidden;
    NSString *src=@R"shader(
#include <metal_stdlib>
using namespace metal;
kernel void finish_dense(device float *y [[buffer(0)]],device const float *bias [[buffer(1)]],
 device const float *x [[buffer(2)]],constant uint2 &params [[buffer(3)]],uint i [[thread_position_in_grid]]){
 float v=y[i]+bias[i%params.x];
 y[i]=params.y ? v+x[i] : max(v,0.0f);
}
)shader";
    NSError *e=nil;
    auto lib=[dev newLibraryWithSource:src options:nil error:&e];
    if(lib)p->epilogue=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"finish_dense"] error:&e];
    if(!p->queue||!p->x||!p->hidden||!p->w1||!p->b1||!p->first||!p->epilogue||
       (w2&&(!p->out||!p->w2||!p->b2||!p->second))){
        NSLog(@"Dense initialization failed %@",e);delete p;return nullptr;
    }
    return p;
 }
}
extern "C" double dispatch_dense(Dense *p,const float *x,float *y){
 @autoreleasepool {
    memcpy(p->x.data.contents,x,p->x.data.length);
    auto cmd=[p->queue commandBuffer];
    if(!cmd)return -1;
    auto finish=[&](MPSMatrix *a,id<MTLBuffer> bias,unsigned residual){
        auto enc=[cmd computeCommandEncoder];
        if(!enc)return false;
        unsigned params[]={(unsigned)a.columns,residual};
        [enc setComputePipelineState:p->epilogue];
        [enc setBuffer:a.data offset:0 atIndex:0];
        [enc setBuffer:bias offset:0 atIndex:1];
        [enc setBuffer:p->x.data offset:0 atIndex:2];
        [enc setBytes:params length:sizeof(params) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(a.rows*a.columns,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding];return true;
    };
    [p->first encodeToCommandBuffer:cmd leftMatrix:p->x rightMatrix:p->w1 resultMatrix:p->hidden];
    if(!finish(p->hidden,p->b1,0))return -1;
    if(p->second){
        [p->second encodeToCommandBuffer:cmd leftMatrix:p->hidden rightMatrix:p->w2 resultMatrix:p->out];
        if(!finish(p->out,p->b2,1))return -1;
    }
    [cmd commit];[cmd waitUntilCompleted];
    if(cmd.status!=MTLCommandBufferStatusCompleted)return -1;
    memcpy(y,p->out.data.contents,p->out.data.length);
    return (cmd.GPUEndTime-cmd.GPUStartTime)*1e6;
 }
}
