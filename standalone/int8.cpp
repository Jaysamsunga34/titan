#include <arm_sme.h>
#include <arm_neon.h>
#include <cmath>
// Four adjacent reduction lanes per spatial position and per output channel.
float pack8(const float* x,signed char* dst,long k,long length){
    float32x4_t peak=vdupq_n_f32(0);
    long count=k*length,i=0;
    for(;i+4<=count;i+=4)peak=vmaxq_f32(peak,vabsq_f32(vld1q_f32(x+i)));
    float maxval=vmaxvq_f32(peak);
    for(;i<count;i++)maxval=fmaxf(maxval,fabsf(x[i]));
    float scale=maxval>1.e-30f?maxval/127.f:1.f;
    float inv=1.f/scale;
    long stride=((length+31)/32)*32;
    for(long p=0;p<k;p+=4){
        long j=0;
        for(;j+8<=length;j+=8){
            int8x8x4_t a;
            for(int r=0;r<4;r++){
                if(p+r>=k){a.val[r]=vdup_n_s8(0);continue;}
                auto s=x+(p+r)*length+j;
                auto lo=vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(s),inv));
                auto hi=vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(s+4),inv));
                a.val[r]=vmovn_s16(vcombine_s16(vmovn_s32(lo),vmovn_s32(hi)));
            }
            vst4_s8(dst+p*stride+j*4,a);
        }
        for(;j<stride;j++)for(int r=0;r<4;r++)
            dst[p*stride+j*4+r]=(j<length && p+r<k)?vcvtns_s32_f32(x[(p+r)*length+j]*inv):0;
    }
    return scale;
}
extern "C" __arm_locally_streaming __arm_new("za")
void dot8(const int8_t*x,const int8_t*w,const float*b,const float*sc,float sx,float*out,long k,long n,long len,bool relu){
    long xs=(len+31)/32*32,ws=(n+31)/32*32;
    auto all=svptrue_b8();
    for(long j=0;j<len;j+=32){
        auto l=svwhilelt_b32_s64(j,len),h=svwhilelt_b32_s64(j+16,len);
        for(long i=0;i<n;i+=32){
            svzero_za();
            for(long p=0;p<k;p+=4){
                auto a=svld1_s8(all,w+p*ws+i*4),d=svld1_s8(all,w+p*ws+i*4+64);
                auto u=svld1_s8(all,x+p*xs+j*4),v=svld1_s8(all,x+p*xs+j*4+64);
                svmopa_za32_s8_m(0,all,all,a,u);
                svmopa_za32_s8_m(1,all,all,a,v);
                svmopa_za32_s8_m(2,all,all,d,u);
                svmopa_za32_s8_m(3,all,all,d,v);
            }
            auto z=svdup_s32(0);
            for(int r=0;r<32 && i+r<n;r++){
                auto a=r<16?svread_hor_za32_s32_m(z,l,0,r):svread_hor_za32_s32_m(z,l,2,r-16);
                auto d=r<16?svread_hor_za32_s32_m(z,h,1,r):svread_hor_za32_s32_m(z,h,3,r-16);
                float scale=sc[i+r]*sx;
                auto u=svadd_n_f32_x(l,svmul_n_f32_x(l,svcvt_f32_s32_x(l,a),scale),b[i+r]);
                auto v=svadd_n_f32_x(h,svmul_n_f32_x(h,svcvt_f32_s32_x(h,d),scale),b[i+r]);
                if(relu){u=svmax_n_f32_x(l,u,0);v=svmax_n_f32_x(h,v,0);}
                float* dest=out+(i+r)*len+j;
                svst1_f32(l,dest,u);
                if(j+16<len)svst1_f32(h,dest+16,v);
            }
        }
    }
}
