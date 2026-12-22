#include <arm_neon.h>
extern "C" void static8(const int8_t*,const int8_t*,const float*,const float*,float,float,float*,uint32_t*,long,long,long,bool,const uint32_t*,float);
static long groups(long c){return (c+3)/4;}
static void encode(const float* x,uint32_t* dst,long c,long len,float scale){
    long stride=padded(len);
    float inv=1.f/scale;
    for(long p=0;p<c;p+=4){
        long j=0;
        for(;j+8<=len;j+=8){
            int8x8x4_t a;
            for(int r=0;r<4;r++){
                if(p+r>=c){a.val[r]=vdup_n_s8(0);continue;}
                auto s=x+(p+r)*len+j;
                auto lo=vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(s),inv));
                auto hi=vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(s+4),inv));
                a.val[r]=vqmovn_s16(vcombine_s16(vqmovn_s32(lo),vqmovn_s32(hi)));
            }
            vst4_s8((int8_t*)(dst+j),a);
        }
        for(;j<stride;j++)for(int r=0;r<4;r++){
            int val=(p+r<c && j<len)?vcvtns_s32_f32(x[(p+r)*len+j]*inv):0;
            ((int8_t*)(dst+j))[r]=val>127?127:val< -128?-128:val;
        }
        dst+=stride;
    }
}
static void pool4(const Stage& s,const uint32_t* in,uint32_t* out){
    long area=s.kh*s.kw;
    for(long g=0;g<groups(s.c);g++){
        for(long y=0;y<s.oh;y++){
            auto row=in+y*s.sh*s.w;
            auto dst=out+y*s.ow;
            long x=0;
            if(s.kw==2 && s.sw==2 && s.kh<=2){
                for(;x+4<=s.ow;x+=4){
                    auto a=vld2q_u32(row+x*2);
                    auto u=vreinterpretq_s8_u32(a.val[0]),v=vreinterpretq_s8_u32(a.val[1]);
                    auto z=s.op==1?vmaxq_s8(u,v):vrhaddq_s8(u,v);
                    if(s.kh==2){
                        auto b=vld2q_u32(row+s.w+x*2);
                        auto p=vreinterpretq_s8_u32(b.val[0]),q=vreinterpretq_s8_u32(b.val[1]);
                        if(s.op==1)z=vmaxq_s8(z,vmaxq_s8(p,q));
                        else{
                            auto lo=vaddq_s16(vaddl_s8(vget_low_s8(u),vget_low_s8(v)),vaddl_s8(vget_low_s8(p),vget_low_s8(q)));
                            auto hi=vaddq_s16(vaddl_high_s8(u,v),vaddl_high_s8(p,q));
                            z=vcombine_s8(vrshrn_n_s16(lo,2),vrshrn_n_s16(hi,2));
                        }
                    }
                    vst1q_u32(dst+x,vreinterpretq_u32_s8(z));
                }
            }
            for(;x<s.ow;x++)for(int lane=0;lane<4;lane++){
                long val=s.op==1?-128:0;
                for(long r=0;r<s.kh;r++)for(long q=0;q<s.kw;q++){
                    int a=((const int8_t*)(row+r*s.w+x*s.sw+q))[lane];
                    val=s.op==1?(val>a?val:a):val+a;
                }
                ((int8_t*)(dst+x))[lane]=s.op==1?val:__builtin_floorf(float(val)/area+.5f);
            }
        }
        in+=padded(s.h*s.w);out+=padded(s.oh*s.ow);
    }
}
static void patches4(const Stage& s,const uint32_t* in,uint32_t* dst){
    for(long g=0;g<groups(s.c);g++){
        for(long r=0;r<s.kh;r++)for(long q=0;q<s.kw;q++){
            for(long y=0;y<s.oh;y++){
                long iy=y*s.sh+r-s.ph, start=q-s.pw;
                auto row=dst+y*s.ow;
                if(iy<0 || iy>=s.h){memset(row,0,4*s.ow);continue;}
                auto line=in+iy*s.w;
                if(s.sw==1){
                    long lo=start<0?-start:0,hi=s.ow<s.w-start?s.ow:s.w-start;
                    if(lo>=hi)memset(row,0,4*s.ow);
                    else{
                        if(lo)memset(row,0,4*lo);
                        memcpy(row+lo,line+(start+lo),4*(hi-lo));
                        if(hi<s.ow)memset(row+hi,0,4*(s.ow-hi));
                    }
                }else for(long x=0;x<s.ow;x++){
                    long ix=start+x*s.sw;
                    row[x]=ix>=0 && ix<s.w?line[ix]:0;
                }
            }
            dst+=padded(s.oh*s.ow);
        }
        in+=padded(s.h*s.w);
    }
}
