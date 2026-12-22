#include <arm_sme.h>
// ZA rows are output channels; columns are contiguous spatial positions.
extern "C" __arm_locally_streaming __arm_new("za")
void conv(const float* x,const float* w,const float* bias,float* out,
          long k,long n,long length,bool relu){
    long stride=(n+31)/32*32;
    for(long j=0;j<length;j+=32){
        auto l=svwhilelt_b32_s64(j,length),h=svwhilelt_b32_s64(j+16,length);
        for(long i=0;i<n;i+=32){
            auto u=svwhilelt_b32_s64(i,n),v=svwhilelt_b32_s64(i+16,n);
            svzero_za();
            #pragma clang loop unroll_count(4)
            for(long p=0;p<k;p++){
                auto src=x+p*length+j;
                auto x0=svld1_f32(l,src),x1=svld1_f32(h,src+(j+16<length?16:0));
                auto w0=svld1_f32(u,w+p*stride+i),w1=svld1_f32(v,w+p*stride+i+16);
                svmopa_za32_f32_m(0,u,l,w0,x0);
                svmopa_za32_f32_m(1,u,h,w0,x1);
                svmopa_za32_f32_m(2,v,l,w1,x0);
                svmopa_za32_f32_m(3,v,h,w1,x1);
            }
            auto z=svdup_f32(0.f);
            for(long r=0;r<32 && i+r<n;r++){
                auto b=svdup_f32(bias[i+r]);
                auto a0=r<16?svread_hor_za32_f32_m(z,l,0,r):svread_hor_za32_f32_m(z,l,2,r-16);
                auto a1=r<16?svread_hor_za32_f32_m(z,h,1,r):svread_hor_za32_f32_m(z,h,3,r-16);
                a0=svadd_f32_x(l,a0,b); a1=svadd_f32_x(h,a1,b);
                if(relu){a0=svmax_f32_x(l,a0,z);a1=svmax_f32_x(h,a1,z);}
                float* dst=out+(i+r)*length+j;
                svst1_f32(l,dst,a0);
                if(j+16<length)svst1_f32(h,dst+16,a1);
            }
        }
    }
}
