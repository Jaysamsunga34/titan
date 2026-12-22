#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <time.h>
#include <cstdint>

extern "C" int width();
extern "C" void run(const float*,const void*const*,float*,float*);

extern "C" void conv(const float*,const float*,const float*,float*,long,long,long,bool);
static void require(bool ok,const char* msg){
    if(!ok){ fprintf(stderr,"titan: %s\n",msg); exit(1); }
}
struct File {
    const char *data;
    long bytes;
    explicit File(const char* path){
        int fd=open(path,O_RDONLY);
        struct stat st{};
        require(fd>=0 && !fstat(fd,&st) && S_ISREG(st.st_mode) &&
                st.st_size>0 && st.st_size<=(1L<<30),"invalid file or size");
        bytes=st.st_size;
        data=(const char*)mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        require(data!=MAP_FAILED,"mapping failed");
    }
    ~File(){munmap((void*)data,bytes);}
};
static long padded(long n){return (n+31)&~31L;}
// TITAN002 extends the dense format with convolution geometry and W8 storage.
struct Layer {
    const float *w,*bias;
    float* expanded=nullptr;
    void load(const char*& p,const char* end,long in,long out,bool quant){
        long stride=padded(out), count=in*stride;
        long bytes=quant?count+8*out:4*(count+out);
        require(end-p>=bytes,"truncated layer");
        if(quant){
            auto scale=(const float*)p;
            auto q=(const int8_t*)(p+4*out);
            expanded=(float*)calloc(count,4);
            require(expanded,"weight allocation failed");
            for(long j=0;j<out;j++){
                require(__builtin_isfinite(scale[j]) && scale[j]>0,"invalid scale");
                for(long i=0;i<in;i++)expanded[i*stride+j]=scale[j]*q[i*stride+j];
            }
            w=expanded;
        }else w=(const float*)p;
        p+=bytes;
        bias=(const float*)(p-4*out);
    }
    ~Layer(){free(expanded);}
};
struct Buffer {
    float* data=nullptr;
    long cap=0;
    float* get(long size){
        if(size>cap){
            data=(float*)realloc(data,size*4);
            require(data,"allocation failed");
            cap=size;
        }
        return data;
    }
    ~Buffer(){free(data);}
};
#include "graph.hpp"
struct Engine {
    Graph graph;
    long kind,k,h,n,channels=1,height=1,widthIn=1,kh=1,kw=1,sh=1,sw=1,ph=0,pw=0,oh=1,ow=1;
    bool conv,relu=false;
    Layer a,b;
    Buffer workspace,result;
    Engine(const File& file){
        if(file.bytes>=8 && (!memcmp(file.data,"TITAN003",8) || !memcmp(file.data,"TITAN004",8))){graph.load(file);return;}
        bool old=file.bytes>=32 && !memcmp(file.data,"TITAN001",8);
        require(old || (file.bytes>=72 && !memcmp(file.data,"TITAN002",8)),"bad model header");
        uint32_t d[16]={};
        memcpy(d,file.data+8,old?24:64);
        for(auto v:d)require(v<=16384,"dimension too large");
        kind=d[0]; k=d[1]; h=d[2]; n=d[3];
        conv=kind==3;
        require(k && h && n && kind<=3 && (kind!=2 || n==k) &&
                ((kind!=0 && !conv)||n==h) && d[4]<=1 && d[5]<=1 &&
                (!old || (!d[4] && !d[5])) && !d[15],"invalid model");
        if(conv){
            relu=d[5]; channels=d[6]; height=d[7]; widthIn=d[8]; kh=d[9]; kw=d[10];
            sh=d[11];sw=d[12];ph=d[13];pw=d[14];
            require(channels*kh*kw==k && height && widthIn && sh && sw &&
                    height+2*ph>=kh && widthIn+2*pw>=kw,"invalid geometry");
            oh=(height+2*ph-kh)/sh+1;ow=(widthIn+2*pw-kw)/sw+1;
        }else for(int i=5;i<16;i++)require(!d[i],"unexpected dense attributes");
        const char* p=file.data+(old?32:72);
        const char* end=file.data+file.bytes;
        a.load(p,end,k,h,d[4]);
        if(kind && !conv)b.load(p,end,h,n,d[4]);
        require(p==end,"trailing data");
    }
    long predict(const float* input,long size){
        if(graph.count)return graph.predict(input,size,result);
        long unit=conv?channels*height*widthIn:k;
        require(size && size%unit==0 && size/unit<=16384,"bad input length");
        long batch=size/unit, spatial=oh*ow,m=batch*spatial;
        require(m<=1L<<26,"too many positions");
        long offset=(!conv && kind)?((m*h+15)&~15L):0;
        long scratch=offset+32*(offset && h>k?h:k);
        bool direct=conv && kh==1 && kw==1 && !ph && !pw && sh==1 && sw==1;
        long total=m*n+(conv?(direct?1:spatial*k):scratch);
        require(total<=(1L<<27),"workspace exceeds 512 MiB");
        float* out=result.get(m*n),*tmp=workspace.get(total-m*n);
        long meta[]={m,k,h,n,conv?0:kind,offset};
        const void* args[]={meta,a.w,a.bias,b.w,b.bias};
        if(!conv){run(input,args,out,tmp);return m*n;}
        for(long t=0;t<batch;t++){
            auto image=input+t*unit;
            if(!direct){
                float* dst=tmp;
                for(long c=0;c<channels;c++)for(long r=0;r<kh;r++)for(long q=0;q<kw;q++)
                    for(long y=0;y<oh;y++){
                        long iy=y*sh+r-ph;
                        if(iy<0 || iy>=height) memset(dst,0,ow*4);
                        else{
                            auto line=image+(c*height+iy)*widthIn;
                            long start=q-pw;
                            if(sw==1){
                                long left=start<0?-start:0;
                                long end=ow<widthIn-start?ow:widthIn-start;
                                if(left>=end)memset(dst,0,ow*4);
                                else{
                                    if(left)memset(dst,0,left*4);
                                    memcpy(dst+left,line+(start+left),(end-left)*4);
                                    if(end<ow)memset(dst+end,0,(ow-end)*4);
                                }
                            }
                            else for(long j=0;j<ow;j++){
                                long x=start+j*sw;
                                dst[j]=(x>=0 && x<widthIn)?line[x]:0;
                            }
                        }
                        dst+=ow;
                    }
            }
            ::conv(direct?image:tmp,a.w,a.bias,out+t*n*spatial,k,n,spatial,relu);
        }
        return m*n;
    }
};
static uint64_t now(){return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);}
static void send(const float* data,long size){
    require(fwrite(data,4,size,stdout)==size_t(size) && !fflush(stdout),"write failed");
}
int main(int argc,char** argv){
    if(argc==2 && !strcmp(argv[1],"--version")){puts("Titan 1.0.0 | Apple M5 | TITAN001-004");return 0;}
    if(argc==2 && !strcmp(argv[1],"--help")){
        puts("titan MODEL --inspect\ntitan MODEL INPUT [--classify | --bench]\ntitan MODEL --serve | --profile\nDefault output: binary float32. --classify prints the highest-logit index per example.");
        return 0;
    }
    bool classify=argc==4 && !strcmp(argv[3],"--classify");
    require(argc==3 || (argc==4 && strcmp(argv[2],"--serve") && strcmp(argv[2],"--profile") && strcmp(argv[2],"--inspect") && (classify || !strcmp(argv[3],"--bench"))),
            "usage: titan model.titan {input.f32 [--bench] | --serve | --profile}");
    char cpu[128]={}; size_t len=sizeof(cpu);
    require(!sysctlbyname("machdep.cpu.brand_string",cpu,&len,nullptr,0)
            && !strcmp(cpu,"Apple M5") && width()==16,"requires Apple M5");
    File model(argv[1]);
    Engine engine(model);
    long unit=engine.graph.count?engine.graph.inputSize:(engine.conv?engine.channels*engine.height*engine.widthIn:engine.k);
    long outputs=engine.graph.count?engine.graph.outputSize:engine.n*engine.oh*engine.ow;
    if(!strcmp(argv[2],"--inspect")){
        printf("%.8s | %ld bytes | input %ld floats | output %ld floats per example\n",model.data,model.bytes,unit,outputs);
        if(engine.graph.count){
            auto& graph=engine.graph;
            printf("%s | %ld stages\n",graph.fixed?"static INT8":graph.stages[0].scales?"dynamic INT8":"FP32",graph.count);
            for(int i=0;i<graph.count;i++){
                auto& a=graph.stages[i];
                printf("%2d  %-8s %ldx%ld  -> %ld x %ld x %ld%s%s\n",i,a.op==0?"conv":a.op==1?"maxpool":"avgpool",a.kh,a.kw,a.n,a.oh,a.ow,a.flags==1?" save":a.flags==2?" add":"",a.relu?" relu":"");
            }
        }else printf("%s | %s\n",engine.conv?"convolution":"dense",engine.a.expanded?"W8":"FP32");
        return 0;
    }
    bool profile=!strcmp(argv[2],"--profile");
    if(profile || !strcmp(argv[2],"--serve")){
        Buffer buffer;
        while(true){
            uint32_t bytes;
            auto got=fread(&bytes,1,4,stdin);
            if(!got && feof(stdin))break;
            require(got==4 && bytes && !(bytes%4) && bytes<=1U<<28,"bad frame");
            float* x=buffer.get(bytes/4);
            require(fread(x,1,bytes,stdin)==bytes,"short frame");
            auto t=now();
            long count=engine.predict(x,bytes/4);
            uint64_t elapsed=now()-t;
            bytes=count*4;
            require(fwrite(&bytes,4,1,stdout)==1,"frame failure");
            if(profile)require(fwrite(&elapsed,8,1,stdout)==1,"profile failure");
            send(engine.result.data,count);
        }
        return 0;
    }
    File input(argv[2]);
    require(input.bytes%4==0,"bad input length");
    auto invoke=[&](){return engine.predict((const float*)input.data,input.bytes/4);};
    long count=invoke();
    if(classify){
        if(engine.graph.count){
            auto& last=engine.graph.stages[engine.graph.count-1];
            require(last.oh*last.ow==1,"classification requires one score per channel");
        }else require(!engine.conv || engine.oh*engine.ow==1,"expected classifier");
        for(long i=0;i<count;i+=outputs){
            long best=0;
            for(long j=0;j<outputs;j++){
                require(__builtin_isfinite(engine.result.data[i+j]),"nonfinite score");
                if(engine.result.data[i+j]>engine.result.data[i+best])best=j;
            }
            printf("%s%ld",i?" ":"",best);
        }
        puts("");return 0;
    }
    send(engine.result.data,count);
    if(argc==4){
        for(int i=0;i<40;i++)invoke();
        uint64_t ns[200];
        for(auto &v:ns){auto t=now();invoke();v=now()-t;}
        for(auto v:ns)fprintf(stderr,"%llu\n",(unsigned long long)v);
    }
}
