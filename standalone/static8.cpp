#include <arm_sme.h>
#include <arm_neon.h>
#include <cstdint>
// Store four neighboring output channels in one word per spatial position.
extern "C" __arm_locally_streaming __arm_new("za")
void static8(const int8_t*x,const int8_t*w,const float*b,const float*sc,float sx,float sy,
             float*out,uint32_t*packed,long k,long n,long len,bool relu,const uint32_t*skip,float ss){
    long xs=(len+31)/32*32,ws=(n+31)/32*32;
    auto all=svptrue_b8();
    for(long j=0;j<len;j+=32){
        auto l=svwhilelt_b32_s64(j,len),h=svwhilelt_b32_s64(j+16,len);
        for(long i=0;i<n;i+=32){
            auto next=w+i*4;
            svzero_za();
            #pragma clang loop unroll_count(4)
            for(long p=0;p<k;p+=4){
                auto a=svld1_s8(all,next+p*ws),d=svld1_s8(all,next+p*ws+64);
                auto u=svld1_s8(all,x+p*xs+j*4),v=svld1_s8(all,x+p*xs+j*4+64);
                svmopa_za32_s8_m(0,all,all,a,u);
                svmopa_za32_s8_m(1,all,all,a,v);
                svmopa_za32_s8_m(2,all,all,d,u);
                svmopa_za32_s8_m(3,all,all,d,v);
            }
            auto z=svdup_s32(0);
            for(int r=0;r<32 && i+r<n;r+=4){
                auto lo=svdup_u32(0),hi=svdup_u32(0);
                long pos=(i+r)/4*xs+j;
                auto left=skip?svld1_u32(l,skip+pos):lo;
                auto right=skip?svld1_u32(h,skip+pos+16):hi;
                #pragma clang loop unroll(full)
                for(int q=0;q<4;q++){
                    long ch=i+r+q;
                    if(ch>=n)break;
                    auto a=r<16?svread_hor_za32_s32_m(z,l,0,r+q):svread_hor_za32_s32_m(z,l,2,r+q-16);
                    auto d=r<16?svread_hor_za32_s32_m(z,h,1,r+q):svread_hor_za32_s32_m(z,h,3,r+q-16);
                    float scale=sc[ch]*sx;
                    auto u=svadd_n_f32_x(l,svmul_n_f32_x(l,svcvt_f32_s32_x(l,a),scale),b[ch]);
                    auto v=svadd_n_f32_x(h,svmul_n_f32_x(h,svcvt_f32_s32_x(h,d),scale),b[ch]);
                    if(skip){
                        auto sl=svextb_s32_x(l,svreinterpret_s32(svlsr_u32_x(l,left,svdup_u32(8*q))));
                        auto sr=svextb_s32_x(h,svreinterpret_s32(svlsr_u32_x(h,right,svdup_u32(8*q))));
                        u=svadd_f32_x(l,u,svmul_n_f32_x(l,svcvt_f32_s32_x(l,sl),ss));
                        v=svadd_f32_x(h,v,svmul_n_f32_x(h,svcvt_f32_s32_x(h,sr),ss));
                    }
                    if(relu){u=svmax_n_f32_x(l,u,0);v=svmax_n_f32_x(h,v,0);}
                    if(out){
                        svst1_f32(l,out+ch*len+j,u);
                        if(j+16<len)svst1_f32(h,out+ch*len+j+16,v);
                    }else{
                        auto u8=svcvt_s32_f32_x(l,svrintn_f32_x(l,svmul_n_f32_x(l,u,sy)));
                        auto v8=svcvt_s32_f32_x(h,svrintn_f32_x(h,svmul_n_f32_x(h,v,sy)));
                        auto lu=svand_n_u32_x(l,svreinterpret_u32(svmin_n_s32_x(l,svmax_n_s32_x(l,u8,-127),127)),255);
                        auto hv=svand_n_u32_x(h,svreinterpret_u32(svmin_n_s32_x(h,svmax_n_s32_x(h,v8,-127),127)),255);
                        lo=svorr_u32_x(l,lo,svlsl_u32_x(l,lu,svdup_u32(8*q)));
                        hi=svorr_u32_x(h,hi,svlsl_u32_x(h,hv,svdup_u32(8*q)));
                    }
                }
                if(!out){
                    svst1_u32(l,packed+pos,lo);
                    svst1_u32(h,packed+pos+16,hi);
                }
            }
        }
    }
}
