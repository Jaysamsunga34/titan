"""Generate fixed register blocks. Preserve reduction order and scalar epilogues."""
def blocked(a,b,d,bias,relu,m,k,n,width,rows,stride,panel=False):
    load=f'{b}+j*{k}+p*{width}' if panel else f'{b}+p*{stride}+j'
    update='acc[r][q]=__builtin_elementwise_fma(w[q],(V)(xval),acc[r][q])' if panel else 'acc[r][q]+=w[q]*xval'
    code=['{ using V = float __attribute__((ext_vector_type(4)));']
    for start,stop,count in [(0,m-m%rows,rows),(m-m%rows,m,m%rows)]:
        if start==stop:
            continue
        loop=f'for(long i={start};i<{stop};i+={count}){{'
        if not panel: code.append(loop)
        for lo,hi,cols in [(0,n-n%width,width),(n-n%width,n,n%width)]:
            if lo==hi:
                continue
            vectors=(cols+3)//4
            if panel: code.append(f'for(long ii={start};ii<{stop};ii+={count*8}){{')
            code.append(f'''for(long j={lo};j<{hi};j+={width}){{
 {f"for(long i=ii;i<ii+{count*8} && i<{stop};i+={count})" if panel else ""}{{
 V acc[{count}][{vectors}]={{}};
 {"#pragma clang loop unroll_count(4)" if panel else ""}
 for(long p=0;p<{k};++p){{
   V w[{vectors}];
   __builtin_memcpy(w,{load},sizeof(w));
   #pragma clang loop unroll(full)
   for(int r=0;r<{count};++r){{
     float xval={a}[(i+r)*{k}+p];
     #pragma clang loop unroll(full)
     for(int q=0;q<{vectors};++q) {update};
   }}
 }}
 for(int r=0;r<{count};++r){{
   for(int q=0;q<{cols};++q){{
     float z=acc[r][q/4][q%4]{bias.replace('[j]', '[j+q]')};
     {d}[(i+r)*{n}+j+q]={'z<0?0:z' if relu else 'z'};
   }}
 }}
}}}}''')
            if panel: code.append('}')
        if not panel: code.append('}')
    return '\n'.join(code+['}'])
