float pack8(const float*,int8_t*,long,long);
extern "C" void dot8(const int8_t*,const int8_t*,const float*,const float*,float,float*,long,long,long,bool);
struct Stage{
    long op,c,h,w,n,kh,kw,sh,sw,ph,pw,oh,ow,k;
    bool relu,direct;
    const float *weights,*bias,*scales=nullptr;
    void parse(const char*& p,const char* end,long channels,long height,long width,bool quant){
        require(end-p>=40,"short stage");
        uint32_t v[10]; memcpy(v,p,40);p+=40;
        for(auto val:v)require(val<=16384,"stage dimension too large");
        c=channels;h=height;w=width;
        op=v[0];n=v[1];kh=v[2];kw=v[3];sh=v[4];sw=v[5];ph=v[6];pw=v[7];relu=v[8];
        require(op<=2 && n && kh && kw && sh && sw && v[8]<=1 && !v[9] &&
                h+2*ph>=kh && w+2*pw>=kw,"invalid stage");
        oh=(h+2*ph-kh)/sh+1;ow=(w+2*pw-kw)/sw+1;
        require(oh<=16384 && ow<=16384 && n*oh*ow<=(1L<<25),"stage too large");
        if(op){require(c==n && !ph && !pw && !relu,"invalid pool");return;}
        k=c*kh*kw;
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
            dot8(packed,(const int8_t*)weights,bias,scales,sx,out,k,n,len,relu);
        }else conv(in,weights,bias,out,k,n,len,relu);
    }
};
struct Graph {
    Stage stages[64]{};
    long count=0,inputSize,outputSize,peak=0,work=0,bytes=0;
    Buffer storage;
    void load(const File& file){
        require(file.bytes>=32,"short graph");
        uint32_t v[6];memcpy(v,file.data+8,24);
        count=v[0];long c=v[2],h=v[3],w=v[4];
        require(count && count<=64 && v[1]<=1 && !v[5] && c && h && w &&
                c<=16384 && h<=16384 && w<=16384,"bad graph");
        inputSize=c*h*w;
        const char *p=file.data+32,*end=file.data+file.bytes;
        for(long i=0;i<count;i++){
            auto& a=stages[i];
            a.parse(p,end,c,h,w,v[1]);
            c=a.n;h=a.oh;w=a.ow;
            outputSize=c*h*w;
            if(i+1<count && outputSize>peak)peak=outputSize;
            if(!a.op){
                if(!a.direct && a.k*h*w>work)work=a.k*h*w;
                long q=(a.k+3)/4*4*padded(h*w);
                if(v[1] && q>bytes)bytes=q;
            }
        }
        require(p==end,"trailing weights");
    }
    long predict(const float* x,long size,Buffer& result){
        require(size && !(size%inputSize) && size/inputSize<=16384,"bad graph input");
        long batch=size/inputSize,space=2*peak+work+bytes/4+1;
        require(space+batch*outputSize<=(1L<<27),"graph workspace too large");
        auto base=storage.get(space),out=result.get(batch*outputSize);
        for(long t=0;t<batch;t++){
            auto src=x+t*inputSize;
            for(long i=0;i<count;i++){
                float* dst=i+1==count?out+t*outputSize:base+(i%2)*peak;
                stages[i].apply(src,dst,base+2*peak,(int8_t*)(base+2*peak+work));
                src=dst;
            }
        }
        return batch*outputSize;
    }
};
