#include <arm_sme.h>
extern "C" __arm_locally_streaming __arm_new("za")
void run(const float*x,const void*const*c,float*out,float*s){
 const long *meta=(const long*)c[0];
 const long batch=meta[0], input=meta[1], hidden=meta[2], output=meta[3], kind=meta[4];
 const float *w=(const float*)c[1], *b=(const float*)c[2];
 float *panel=s+meta[5];
 if(kind==0){
 const long cols=hidden;
{
 const long M=batch,K=input,N=cols,S=((cols+31)/32)*32;
 for(long i=0;i<M;i+=32){
   long top=M-i<16?M-i:16, bottom=M-i>16?(M-i<32?M-i-16:16):0;
   auto u=svwhilelt_b32_s64(0L,top), v=svwhilelt_b32_s64(0L,bottom);
   // Load rows vertically, then spill horizontal K slices to the panel.
   for(long p=0;p<K;p+=16){
     auto mask=svwhilelt_b32_s64(p,K);
     for(long r=0;r<top;r++) svld1_ver_za32(0,r,mask,x+(i+r)*K+p);
     for(long r=0;r<bottom;r++) svld1_ver_za32(1,r,mask,x+(i+16+r)*K+p);
     for(long r=0;r<16 && p+r<K;r++){
       svst1_hor_za32(0,r,u,panel+32*(p+r));
       svst1_hor_za32(1,r,v,panel+32*(p+r)+16);
     }
   }
   for(long j=0;j<N;j+=32){
     auto l=svwhilelt_b32_s64(j,N), h=svwhilelt_b32_s64(j+16,N);
     svzero_za();
     #pragma clang loop unroll_count(4)
     for(long p=0;p<K;p++){
       auto x0=svld1_f32(u,panel+p*32),x1=svld1_f32(v,panel+p*32+16);
       auto w0=svld1_f32(l,w+p*S+j),w1=svld1_f32(h,w+p*S+j+16);
       svmopa_za32_f32_m(0,u,l,x0,w0);
       svmopa_za32_f32_m(1,u,h,x0,w1);
       svmopa_za32_f32_m(2,v,l,x1,w0);
       svmopa_za32_f32_m(3,v,h,x1,w1);
     }
     auto z=svdup_f32(0.f);
     auto bias0=svld1_f32(l,b+j);
     auto bias1=j+16<N?svld1_f32(h,b+j+16):z;
     for(long r=0;r<top;r++){
       auto a0=svadd_f32_x(l,bias0,svread_hor_za32_f32_m(z,l,0,r));
       auto a1=svadd_f32_x(h,bias1,svread_hor_za32_f32_m(z,h,1,r));
       
       
       auto dst=out+(i+0+r)*N+j;
       svst1_f32(l,dst,a0);
       if(j+16<N) svst1_f32(h,dst+16,a1);
     }for(long r=0;r<bottom;r++){
       auto a0=svadd_f32_x(l,bias0,svread_hor_za32_f32_m(z,l,2,r));
       auto a1=svadd_f32_x(h,bias1,svread_hor_za32_f32_m(z,h,3,r));
       
       
       auto dst=out+(i+16+r)*N+j;
       svst1_f32(l,dst,a0);
       if(j+16<N) svst1_f32(h,dst+16,a1);
     }
   }
 }
}
 } else {
 {const long cols=hidden;
{
 const long M=batch,K=input,N=cols,S=((cols+31)/32)*32;
 for(long i=0;i<M;i+=32){
   long top=M-i<16?M-i:16, bottom=M-i>16?(M-i<32?M-i-16:16):0;
   auto u=svwhilelt_b32_s64(0L,top), v=svwhilelt_b32_s64(0L,bottom);
   // Load rows vertically, then spill horizontal K slices to the panel.
   for(long p=0;p<K;p+=16){
     auto mask=svwhilelt_b32_s64(p,K);
     for(long r=0;r<top;r++) svld1_ver_za32(0,r,mask,x+(i+r)*K+p);
     for(long r=0;r<bottom;r++) svld1_ver_za32(1,r,mask,x+(i+16+r)*K+p);
     for(long r=0;r<16 && p+r<K;r++){
       svst1_hor_za32(0,r,u,panel+32*(p+r));
       svst1_hor_za32(1,r,v,panel+32*(p+r)+16);
     }
   }
   for(long j=0;j<N;j+=32){
     auto l=svwhilelt_b32_s64(j,N), h=svwhilelt_b32_s64(j+16,N);
     svzero_za();
     #pragma clang loop unroll_count(4)
     for(long p=0;p<K;p++){
       auto x0=svld1_f32(u,panel+p*32),x1=svld1_f32(v,panel+p*32+16);
       auto w0=svld1_f32(l,w+p*S+j),w1=svld1_f32(h,w+p*S+j+16);
       svmopa_za32_f32_m(0,u,l,x0,w0);
       svmopa_za32_f32_m(1,u,h,x0,w1);
       svmopa_za32_f32_m(2,v,l,x1,w0);
       svmopa_za32_f32_m(3,v,h,x1,w1);
     }
     auto z=svdup_f32(0.f);
     auto bias0=svld1_f32(l,b+j);
     auto bias1=j+16<N?svld1_f32(h,b+j+16):z;
     for(long r=0;r<top;r++){
       auto a0=svadd_f32_x(l,bias0,svread_hor_za32_f32_m(z,l,0,r));
       auto a1=svadd_f32_x(h,bias1,svread_hor_za32_f32_m(z,h,1,r));
       a0=svmax_f32_x(l,a0,z); a1=svmax_f32_x(h,a1,z);
       
       auto dst=s+(i+0+r)*N+j;
       svst1_f32(l,dst,a0);
       if(j+16<N) svst1_f32(h,dst+16,a1);
     }for(long r=0;r<bottom;r++){
       auto a0=svadd_f32_x(l,bias0,svread_hor_za32_f32_m(z,l,2,r));
       auto a1=svadd_f32_x(h,bias1,svread_hor_za32_f32_m(z,h,3,r));
       a0=svmax_f32_x(l,a0,z); a1=svmax_f32_x(h,a1,z);
       
       auto dst=s+(i+16+r)*N+j;
       svst1_f32(l,dst,a0);
       if(j+16<N) svst1_f32(h,dst+16,a1);
     }
   }
 }
}
 }
 const long cols=output;
 const float *w2=(const float*)c[3], *b2=(const float*)c[4];
 if(kind==1){
{
 const long M=batch,K=hidden,N=cols,S=((cols+31)/32)*32;
 for(long i=0;i<M;i+=32){
   long top=M-i<16?M-i:16, bottom=M-i>16?(M-i<32?M-i-16:16):0;
   auto u=svwhilelt_b32_s64(0L,top), v=svwhilelt_b32_s64(0L,bottom);
   // Load rows vertically, then spill horizontal K slices to the panel.
   for(long p=0;p<K;p+=16){
     auto mask=svwhilelt_b32_s64(p,K);
     for(long r=0;r<top;r++) svld1_ver_za32(0,r,mask,s+(i+r)*K+p);
     for(long r=0;r<bottom;r++) svld1_ver_za32(1,r,mask,s+(i+16+r)*K+p);
     for(long r=0;r<16 && p+r<K;r++){
       svst1_hor_za32(0,r,u,panel+32*(p+r));
       svst1_hor_za32(1,r,v,panel+32*(p+r)+16);
     }
   }
   for(long j=0;j<N;j+=32){
     auto l=svwhilelt_b32_s64(j,N), h=svwhilelt_b32_s64(j+16,N);
     svzero_za();
     #pragma clang loop unroll_count(4)
     for(long p=0;p<K;p++){
       auto x0=svld1_f32(u,panel+p*32),x1=svld1_f32(v,panel+p*32+16);
       auto w0=svld1_f32(l,w2+p*S+j),w1=svld1_f32(h,w2+p*S+j+16);
       svmopa_za32_f32_m(0,u,l,x0,w0);
       svmopa_za32_f32_m(1,u,h,x0,w1);
       svmopa_za32_f32_m(2,v,l,x1,w0);
       svmopa_za32_f32_m(3,v,h,x1,w1);
     }
     auto z=svdup_f32(0.f);
     auto bias0=svld1_f32(l,b2+j);
     auto bias1=j+16<N?svld1_f32(h,b2+j+16):z;
     for(long r=0;r<top;r++){
       auto a0=svadd_f32_x(l,bias0,svread_hor_za32_f32_m(z,l,0,r));
       auto a1=svadd_f32_x(h,bias1,svread_hor_za32_f32_m(z,h,1,r));
       
       
       auto dst=out+(i+0+r)*N+j;
       svst1_f32(l,dst,a0);
       if(j+16<N) svst1_f32(h,dst+16,a1);
     }for(long r=0;r<bottom;r++){
       auto a0=svadd_f32_x(l,bias0,svread_hor_za32_f32_m(z,l,2,r));
       auto a1=svadd_f32_x(h,bias1,svread_hor_za32_f32_m(z,h,3,r));
       
       
       auto dst=out+(i+16+r)*N+j;
       svst1_f32(l,dst,a0);
       if(j+16<N) svst1_f32(h,dst+16,a1);
     }
   }
 }
}
 }else{
{
 const long M=batch,K=hidden,N=cols,S=((cols+31)/32)*32;
 for(long i=0;i<M;i+=32){
   long top=M-i<16?M-i:16, bottom=M-i>16?(M-i<32?M-i-16:16):0;
   auto u=svwhilelt_b32_s64(0L,top), v=svwhilelt_b32_s64(0L,bottom);
   // Load rows vertically, then spill horizontal K slices to the panel.
   for(long p=0;p<K;p+=16){
     auto mask=svwhilelt_b32_s64(p,K);
     for(long r=0;r<top;r++) svld1_ver_za32(0,r,mask,s+(i+r)*K+p);
     for(long r=0;r<bottom;r++) svld1_ver_za32(1,r,mask,s+(i+16+r)*K+p);
     for(long r=0;r<16 && p+r<K;r++){
       svst1_hor_za32(0,r,u,panel+32*(p+r));
       svst1_hor_za32(1,r,v,panel+32*(p+r)+16);
     }
   }
   for(long j=0;j<N;j+=32){
     auto l=svwhilelt_b32_s64(j,N), h=svwhilelt_b32_s64(j+16,N);
     svzero_za();
     #pragma clang loop unroll_count(4)
     for(long p=0;p<K;p++){
       auto x0=svld1_f32(u,panel+p*32),x1=svld1_f32(v,panel+p*32+16);
       auto w0=svld1_f32(l,w2+p*S+j),w1=svld1_f32(h,w2+p*S+j+16);
       svmopa_za32_f32_m(0,u,l,x0,w0);
       svmopa_za32_f32_m(1,u,h,x0,w1);
       svmopa_za32_f32_m(2,v,l,x1,w0);
       svmopa_za32_f32_m(3,v,h,x1,w1);
     }
     auto z=svdup_f32(0.f);
     auto bias0=svld1_f32(l,b2+j);
     auto bias1=j+16<N?svld1_f32(h,b2+j+16):z;
     for(long r=0;r<top;r++){
       auto a0=svadd_f32_x(l,bias0,svread_hor_za32_f32_m(z,l,0,r));
       auto a1=svadd_f32_x(h,bias1,svread_hor_za32_f32_m(z,h,1,r));
       
       auto src=x+(i+0+r)*N+j;
       a0=svadd_f32_x(l,a0,svld1_f32(l,src));
       if(j+16<N) a1=svadd_f32_x(h,a1,svld1_f32(h,src+16));
       auto dst=out+(i+0+r)*N+j;
       svst1_f32(l,dst,a0);
       if(j+16<N) svst1_f32(h,dst+16,a1);
     }for(long r=0;r<bottom;r++){
       auto a0=svadd_f32_x(l,bias0,svread_hor_za32_f32_m(z,l,2,r));
       auto a1=svadd_f32_x(h,bias1,svread_hor_za32_f32_m(z,h,3,r));
       
       auto src=x+(i+16+r)*N+j;
       a0=svadd_f32_x(l,a0,svld1_f32(l,src));
       if(j+16<N) a1=svadd_f32_x(h,a1,svld1_f32(h,src+16));
       auto dst=out+(i+16+r)*N+j;
       svst1_f32(l,dst,a0);
       if(j+16<N) svst1_f32(h,dst+16,a1);
     }
   }
 }
}
 }
 }
}
extern "C" __arm_locally_streaming int width(){return svcntw();}
