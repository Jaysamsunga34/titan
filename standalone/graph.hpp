float pack8(const float*,int8_t*,long,long);
extern "C" void dot8(const int8_t*,const int8_t*,const float*,const float*,float,float*,long,long,long,bool);
struct Stage{
    long op,c,h,w,n,kh,kw,sh,sw,ph,pw,oh,ow,k;
    bool relu,direct;
    int flags=0; float scale=1;
    const float *weights,*bias,*scales=nullptr;
    void parse(const char*& p,const char* end,long channels,long height,long width,bool quant,bool v4,bool fixed){
        require(end-p>=40,"short stage");
        uint32_t v[10]; memcpy(v,p,40);p+=40;
        for(auto val:v)require(val<=16384,"stage dimension too large");
        c=channels;h=height;w=width;
        op=v[0];n=v[1];kh=v[2];kw=v[3];sh=v[4];sw=v[5];ph=v[6];pw=v[7];relu=v[8];
        require(op<=2 && n && kh && kw && sh && sw && v[8]<=1 && v[9]<=(v4?2:0) &&
                h+2*ph>=kh && w+2*pw>=kw,"invalid stage");
        flags=v[9];
        oh=(h+2*ph-kh)/sh+1;ow=(w+2*pw-kw)/sw+1;
        require(oh<=16384 && ow<=16384 && n*oh*ow<=(1L<<25),"stage too large");
        if(op){require(c==n && !ph && !pw && !relu,"invalid pool");return;}
        k=(fixed?(c+3)/4*4:c)*kh*kw;
        require(k<=16384,"reduction too large");
        direct=kh==1 && kw==1 && sh==1 && sw==1 && !ph && !pw;
        long bytes=quant?((k+3)/4*4)*padded(n):4*k*padded(n);
        require(end-p>=bytes+(quant?8:4)*n,"short weights");
        if(quant){
            scales=(const float*)p;p+=n*4;
            for(long i=0;i<n;i++)require(scales[i]>0 && __builtin_isfinite(scales[i]),"bad scale");
        }
        weights=(const float*)p;p+=bytes;
        bias=(const float*)p;p+=4*n;
    }
    void apply(const float* in,float* out,float* scratch,int8_t* packed)const{
        long len=oh*ow;
        if(op){
            for(long ch=0;ch<c;ch++)for(long y=0;y<oh;y++)for(long x=0;x<ow;x++){
                const float* start=in+(ch*h+y*sh)*w+x*sw;
                float z=op==1?*start:0;
                for(long r=0;r<kh;r++)for(long q=0;q<kw;q++){
                    float a=start[r*w+q];
                    z=op==1?(a>z?a:z):z+a;
                }
                *out++=op==1?z:z/(kh*kw);
            }
            return;
        }
        if(!direct){
            float* dst=scratch;
            for(long ch=0;ch<c;ch++)for(long r=0;r<kh;r++)for(long q=0;q<kw;q++)
                for(long y=0;y<oh;y++){
                    long iy=y*sh+r-ph;
                    if(iy<0 || iy>=h)memset(dst,0,ow*4);
                    else{
                        auto line=in+(ch*h+iy)*w;
                        long start=q-pw;
                        if(sw==1){
                            long l=start<0?-start:0,e=ow<w-start?ow:w-start;
                            if(l>=e)memset(dst,0,ow*4);
                            else{
                                if(l)memset(dst,0,l*4);
                                memcpy(dst+l,line+(start+l),(e-l)*4);
                                if(e<ow)memset(dst+e,0,(ow-e)*4);
                            }
                        }else for(long j=0;j<ow;j++){
                            long ix=start+j*sw;
                            dst[j]=(ix>=0 && ix<w)?line[ix]:0;
                        }
                    }
                    dst+=ow;
                }
            in=scratch;
        }
        if(scales){
            float sx=pack8(in,packed,k,len);
            dot8(packed,(const int8_t*)weights,bias,scales,sx,out,k,n,len,relu && flags!=2);
        }else conv(in,weights,bias,out,k,n,len,relu && flags!=2);
    }
};
#include "packed.hpp"
struct Graph {
    bool fixed=false;float initial=1;long saved=0;
    Stage stages[64]{};
    long count=0,inputSize,outputSize,peak=0,work=0,bytes=0;
    Buffer storage;
    void load(const File& file){
        require(file.bytes>=32,"short graph");
        uint32_t v[6];memcpy(v,file.data+8,24);
        bool v4=!memcmp(file.data,"TITAN004",8);
        fixed=v4 && v[1]==2;
        count=v[0];long c=v[2],h=v[3],w=v[4];
        require(count && count<=64 && v[1]<=(v4?2:1) && (fixed || !v[5]) && c && h && w &&
                c<=16384 && h<=16384 && w<=16384,"bad graph");
        inputSize=c*h*w;
        if(fixed){
            memcpy(&initial,v+5,4);
            require(initial>0 && __builtin_isfinite(initial),"bad input scale");
            peak=groups(c)*padded(h*w);
        }
        long skip=-1;
        const char *p=file.data+32,*end=file.data+file.bytes;
        for(long i=0;i<count;i++){
            auto& a=stages[i];
            if(fixed){
                require(end-p>=4,"missing scale");
                memcpy(&a.scale,p,4);p+=4;
                require(a.scale>0 && __builtin_isfinite(a.scale),"bad activation scale");
            }
            a.parse(p,end,c,h,w,v[1],v4,fixed);
            if(a.flags==1){
                require(skip<0 && !a.op,"bad residual start");
                skip=i;
                long sz=fixed?groups(c)*padded(h*w):c*h*w;
                if(sz>saved)saved=sz;
            }
            if(a.flags==2){
                require(skip>=0 && !a.op && stages[skip].c==a.n && stages[skip].h==a.oh && stages[skip].w==a.ow,"bad residual end");
                skip=-1;
            }
            c=a.n;h=a.oh;w=a.ow;
            outputSize=c*h*w;
            if(fixed){
                require(!a.op || i+1<count,"end on convolution");
                long sz=groups(c)*padded(h*w);
                if(sz>peak)peak=sz;
                long patch=a.op || a.direct?0:a.k/4*padded(h*w);
                if(patch>work)work=patch;
                continue;
            }
            if(i+1<count && outputSize>peak)peak=outputSize;
            if(!a.op){
                if(!a.direct && a.k*h*w>work)work=a.k*h*w;
                long q=(a.k+3)/4*4*padded(h*w);
                if(v[1] && q>bytes)bytes=q;
            }
        }
        require(skip<0 && p==end,"trailing weights");
    }
    long predict(const float* x,long size,Buffer& result){
        require(size && !(size%inputSize) && size/inputSize<=16384,"bad graph input");
        long batch=size/inputSize,space=2*peak+work+bytes/4+saved+1;
        require(space+batch*outputSize<=(1L<<27),"graph workspace too large");
        auto base=storage.get(space),out=result.get(batch*outputSize);
        float* residual=base+2*peak+work+bytes/4;
        for(long t=0;t<batch;t++){
            if(fixed){
                auto src=(uint32_t*)base,dst=src+peak,patch=dst+peak;
                auto stash=(uint32_t*)residual;
                float sx=initial,ss=1;
                encode(x+t*inputSize,src,stages[0].c,stages[0].h*stages[0].w,sx);
                for(long i=0;i<count;i++){
                    auto& a=stages[i];
                    if(a.flags==1){
                        memcpy(stash,src,4*groups(a.c)*padded(a.h*a.w));
                        ss=sx;
                    }
                    if(a.op)pool4(a,src,dst);
                    else{
                        if(!a.direct)patches4(a,src,patch);
                        static8((int8_t*)(a.direct?src:patch),(const int8_t*)a.weights,a.bias,a.scales,sx,1/a.scale,
                            i+1==count?out+t*outputSize:nullptr,dst,a.k,a.n,a.oh*a.ow,a.relu,a.flags==2?stash:nullptr,ss);
                        sx=a.scale;
                    }
                    auto swap=src;src=dst;dst=swap;
                }
                continue;
            }
            auto src=x+t*inputSize;
            for(long i=0;i<count;i++){
                float* dst=i+1==count?out+t*outputSize:base+(i%2)*peak;
                auto& a=stages[i];
                if(a.flags==1)memcpy(residual,src,4*a.c*a.h*a.w);
                stages[i].apply(src,dst,base+2*peak,(int8_t*)(base+2*peak+work));
                if(a.flags==2)for(long j=0;j<a.n*a.oh*a.ow;j++){
                    float z=dst[j]+residual[j];dst[j]=a.relu && z<0?0:z;
                }
                src=dst;
            }
        }
        return batch*outputSize;
    }
};
