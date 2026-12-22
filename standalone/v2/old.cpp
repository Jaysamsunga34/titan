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
int main(int argc,char** argv){
    require(argc==3 || (argc==4 && !strcmp(argv[3],"--bench")),
            "usage: titan model.titan input.f32 [--bench] > output.f32");
    char cpu[128]={}; size_t len=sizeof(cpu);
    require(!sysctlbyname("machdep.cpu.brand_string",cpu,&len,nullptr,0)
            && !strcmp(cpu,"Apple M5") && width()==16,"requires Apple M5");
    File model(argv[1]),input(argv[2]);
    require(model.bytes>=32 && !memcmp(model.data,"TITAN001",8),"bad model header");
    uint32_t dims[6];
    memcpy(dims,model.data+8,24);
    long kind=dims[0],k=dims[1],h=dims[2],n=dims[3];
    require(kind<=2 && k && h && n && k<=16384 && h<=16384 && n<=16384 &&
            (!kind?n==h:kind!=2 || n==k) && !dims[4] && !dims[5],"bad dimensions");
    long first=k*padded(h)+h;
    require(model.bytes==32+4*(first+(kind?h*padded(n)+n:0)),"bad weight length");
    long m=input.bytes/(4*k);
    require(input.bytes==4*m*k && m>0 && m<=16384,"bad input length");
    long offset=kind?((m*h+15)&~15L):0;
    long scratch=offset+32*(kind && h>k?h:k);
    require(scratch+m*n<=(1L<<27),"workspace exceeds 512 MiB");
    float *out=(float*)malloc(4*m*n),*tmp=(float*)malloc(4*scratch);
    require(out && tmp,"allocation failed");
    long meta[]={m,k,h,n,kind,offset};
    auto w=(const float*)(model.data+32);
    const void* args[]={meta,w,w+k*padded(h),kind?w+first:nullptr,kind?w+first+h*padded(n):nullptr};
    auto invoke=[&](){run((const float*)input.data,args,out,tmp);};
    invoke();
    require(fwrite(out,4,m*n,stdout)==size_t(m*n) && !fflush(stdout),"write failed");
    if(argc==4){
        for(int i=0;i<40;i++)invoke();
        uint64_t ns[200];
        for(auto &v:ns){
            auto t=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            invoke();
            v=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-t;
        }
        for(auto v:ns) fprintf(stderr,"%llu\n",(unsigned long long)v);
    }
    free(out); free(tmp);
}
