"""Generate fixed register blocks. Preserve reduction order and scalar epilogues."""
def blocked(a,b,d,bias,relu,m,k,n,width,rows,stride):
    code=['{ using V = float __attribute__((ext_vector_type(4)));']
    for start,stop,count in [(0,m-m%rows,rows),(m-m%rows,m,m%rows)]:
        if start==stop:
            continue
        code.append(f'for(long i={start};i<{stop};i+={count}){{')
        for lo,hi,cols in [(0,n-n%width,width),(n-n%width,n,n%width)]:
            if lo==hi:
                continue
            vectors=(cols+3)//4
            code.append(f'''for(long j={lo};j<{hi};j+={width}){{
 V acc[{count}][{vectors}]={{}};
 for(long p=0;p<{k};++p){{
   V w[{vectors}];
   __builtin_memcpy(w,{b}+p*{stride}+j,sizeof(w));
   #pragma clang loop unroll(full)
   for(int r=0;r<{count};++r){{
     float xval={a}[(i+r)*{k}+p];
     #pragma clang loop unroll(full)
     for(int q=0;q<{vectors};++q) acc[r][q]+=w[q]*xval;
   }}
 }}
 for(int r=0;r<{count};++r){{
   for(int q=0;q<{cols};++q){{
     float z=acc[r][q/4][q%4]{bias.replace('[j]', '[j+q]')};
     {d}[(i+r)*{n}+j+q]={'z<0?0:z' if relu else 'z'};
   }}
 }}
}}''')
        code.append('}')
    return '\n'.join(code+['}'])
