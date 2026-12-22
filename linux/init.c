#include <stdio.h>
#include <stdlib.h>
#include <sys/utsname.h>
#include <time.h>
#include <math.h>
#include <unistd.h>
static int failed; extern void all(void);
static float out[4096],tmp[16384];
static long long now(void){
 struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return 1000000000LL*t.tv_sec+t.tv_nsec;
}
void test(int m,int k,int n,int level,void(*fn)(const float*,const float*const*,float*,float*),const float*x,const float*const*c,const float*y){
 for(int r=0;r<600;r++)fn(x,c,out,tmp);
 float max=0;
 for(int i=0;i<m*n;i++){
  float e=fabsf(y[i]-out[i]);if(e>max)max=e;
  if(!(e<=1e-5f+1e-4f*fabsf(y[i]))){failed=1;puts("FAIL");return;}
 }
 printf("TITAN %d %d %d O%d error %.8g ns_per_call",m,k,n,level,max);
 for(int r=0;r<11;r++){
  long long t=now();for(int j=0;j<20;j++)fn(x,c,out,tmp);
  printf(" %lld",(now()-t)/20);
 }
 puts("");
}
int main(void){
 struct utsname u;uname(&u);setbuf(stdout,NULL);
 printf("TITAN %s %s %s\n",u.sysname,u.release,u.machine);all();puts(failed?"BENCH_FAILED":"BENCH_DONE");if(getpid()!=1)return failed;for(;;)pause();
}
