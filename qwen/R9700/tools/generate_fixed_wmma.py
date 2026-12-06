from pathlib import Path

signatures = {
    (6144, 5120): (8, 12, 13, 14, 23),
    (1024, 5120): (8, 12, 13, 14),
    (5120, 6144): (8, 12, 13, 14, 23),
    (12288, 5120): (12, 13, 14, 23),
    (10240, 5120): (12, 13, 14, 20, 23),
    (5120, 17408): (12, 13, 14, 20, 21, 23),
    (17408, 5120): (11, 12, 13, 14, 20, 23),
}

def decode(t: int, k: int) -> str:
    if t == 8:
        return f"""const unsigned kb=kval>>5,qidx=kval&31u; const unsigned char*p=raw+((n0+nn)*{k//32}u+kb)*34u;
        const unsigned short db=(unsigned short)p[0]|((unsigned short)p[1]<<8); wval=(float)__builtin_bit_cast(_Float16,db)*(float)(signed char)p[2u+qidx];"""
    if t == 20:
        return f"""constexpr int lut[16]={{-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}};
        const unsigned kb=kval>>5,qidx=kval&31u; const unsigned char*p=raw+((n0+nn)*{k//32}u+kb)*18u;
        const unsigned short db=(unsigned short)p[0]|((unsigned short)p[1]<<8); const unsigned z=p[2u+(qidx&15u)]; wval=(float)__builtin_bit_cast(_Float16,db)*(float)lut[qidx<16u?(z&15u):(z>>4)];"""
    prefix = f"const unsigned kb=kval>>8,qidx=kval&255u; const unsigned char*p=raw+((n0+nn)*{k//256}u+kb)*"
    if t in (12, 13):
        bs, qo = (144, 16) if t == 12 else (176, 48)
        high = "" if t == 12 else "q+=((p[16u+(qidx&31u)]>>group)&1u)*16u;"
        return prefix + f"""{bs}u; const unsigned short db=(unsigned short)p[0]|((unsigned short)p[1]<<8),mb=(unsigned short)p[2]|((unsigned short)p[3]<<8);
        const float d=(float)__builtin_bit_cast(_Float16,db),dm=(float)__builtin_bit_cast(_Float16,mb); const unsigned group=qidx>>5,g=group&3u;
        const unsigned sc=group<4u?(p[4u+g]&63u):((p[12u+g]&15u)|((p[4u+g]>>6)<<4)); const unsigned mn=group<4u?(p[8u+g]&63u):((p[12u+g]>>4)|((p[8u+g]>>6)<<4));
        unsigned q=(p[{qo}u+(group>>1)*32u+(qidx&31u)]>>((group&1u)*4u))&15u; {high} wval=d*(float)sc*(float)q-dm*(float)mn;"""
    if t == 14:
        return prefix + """210u; const unsigned short db=(unsigned short)p[208]|((unsigned short)p[209]<<8); const float d=(float)__builtin_bit_cast(_Float16,db);
        const unsigned half=qidx>>7,l=qidx&127u,j=l&31u,part=l>>5; const unsigned low=(part<2u?p[half*64u+j+part*32u]:(p[half*64u+j+(part-2u)*32u]>>4))&15u;
        const unsigned high=(p[128u+half*32u+j]>>(2u*part))&3u; const int q=(int)(low|(high<<4))-32; const signed char*sc=(const signed char*)(p+192u);
        wval=d*(float)sc[half*8u+(j>>4)+2u*part]*(float)q;"""
    if t == 11:
        return prefix + """110u; const unsigned g=qidx>>4,bank=qidx>>7,seg=(qidx&127u)>>4,j=seg>>1,part=seg&1u,l=qidx&15u;
        const unsigned z=(p[32u+bank*32u+part*16u+l]>>(2u*j))&3u,bit=1u<<(bank*4u+j); const int q=(int)z-((p[part*16u+l]&bit)?0:4);
        const unsigned lo=g<8u?(p[96u+g]&15u):(p[96u+g-8u]>>4),hi=(p[104u+(g&3u)]>>(2u*(g>>2)))&3u; const int sc=(int)(lo|(hi<<4))-32;
        const unsigned short db=(unsigned short)p[108]|((unsigned short)p[109]<<8); wval=(float)__builtin_bit_cast(_Float16,db)*(float)sc*(float)q;"""
    if t == 23:
        return prefix + """136u; constexpr int lut[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}; const unsigned g=qidx>>5;
        const unsigned lo=(p[4u+(g>>1)]>>(4u*(g&1u)))&15u,hi=(((unsigned)p[2]|((unsigned)p[3]<<8))>>(2u*g))&3u; const int sc=(int)(lo|(hi<<4))-32;
        const unsigned z=p[8u+g*16u+(qidx&15u)],code=(qidx&31u)<16u?(z&15u):(z>>4); const unsigned short db=(unsigned short)p[0]|((unsigned short)p[1]<<8);
        wval=(float)__builtin_bit_cast(_Float16,db)*(float)sc*(float)lut[code];"""
    if t == 21:
        return prefix + """110u; const unsigned pair=qidx>>6,half=(qidx>>5)&1u,l=(qidx&31u)>>3,j=qidx&7u; const unsigned char*qs=p+2u+pair*16u+half*8u;
        const unsigned high=(p[66u+pair*2u+half]>>(2u*l+(j>>2)))&1u,index=qs[2u*l+(j>>2)]|(high<<8),packed=light_iq3s_grid[index]; int value=(int)((packed>>(8u*(j&3u)))&255u);
        if((p[74u+pair*8u+half*4u+l]>>j)&1u)value=-value; const unsigned ps=p[106u+pair],nib=half?(ps>>4):(ps&15u); const unsigned short db=(unsigned short)p[0]|((unsigned short)p[1]<<8);
        wval=(float)__builtin_bit_cast(_Float16,db)*(float)(1u+2u*nib)*(float)value;"""
    raise ValueError(t)

generated = []
compensated = []
for (n, k), types in signatures.items():
    for t in types:
        name = f"light_fixed_t{t}_n{n}_k{k}"
        source = f'''extern "C" __global__ __launch_bounds__(512,1) void {name}(float*__restrict__ out,const _Float16*__restrict__ x,const unsigned char*__restrict__ raw){{
  constexpr unsigned N={n}u,K={k}u; const unsigned tid=threadIdx.x,wave=tid>>5,lane=tid&31u,n0=blockIdx.x*32u,wm=wave>>1,wn=wave&1u;
  const unsigned parity=lane>>4,m=lane&15u,n=lane&15u; __shared__ _Float16 sw[2048]; light_f8 c[4]={{{{0}}}};
  for(unsigned k0=0;k0<K;k0+=64u){{
    #pragma unroll
    for(unsigned load=tid;load<2048u;load+=512u){{const unsigned kk=load>>5,nn=load&31u,kval=k0+kk;float wval;{decode(t,k)} sw[load]=(_Float16)wval;}}__syncthreads();
    #pragma unroll
    for(unsigned ks=0;ks<64u;ks+=16u){{light_h8 b;
      #pragma unroll
      for(unsigned i=0;i<8u;++i){{const unsigned ki=ks+2u*i+parity;b[i]=sw[ki*32u+wn*16u+n];}}
      #pragma unroll
      for(unsigned mb=0;mb<4u;++mb){{light_h8 a;
        #pragma unroll
        for(unsigned i=0;i<8u;++i){{const unsigned ki=ks+2u*i+parity;a[i]=x[(unsigned long long)((wm+8u*mb)*16u+m)*K+k0+ki];}}
        c[mb]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a,b,c[mb]);}}
    }}__syncthreads();}}
  #pragma unroll
  for(unsigned mb=0;mb<4u;++mb)for(unsigned i=0;i<8u;++i)out[(unsigned long long)((wm+8u*mb)*16u+2u*i+parity)*N+n0+wn*16u+n]=c[mb][i];
}}'''
        generated.append((name, source, t))
        if n in (10240, 12288) and k == 5120:
            cname = name + "_compensated"
            csource = f'''extern "C" __global__ __launch_bounds__(512,1) void {cname}(float*__restrict__ out,const _Float16*__restrict__ x,const unsigned char*__restrict__ raw){{
  constexpr unsigned N={n}u,K={k}u; const unsigned tid=threadIdx.x,wave=tid>>5,lane=tid&31u,n0=blockIdx.x*32u,wm=wave>>1,wn=wave&1u;
  const unsigned parity=lane>>4,m=lane&15u,n=lane&15u; __shared__ float sw[2048]; light_f8 c[4]={{{{0}}}},r[4]={{{{0}}}};
  for(unsigned k0=0;k0<K;k0+=64u){{
    #pragma unroll
    for(unsigned load=tid;load<2048u;load+=512u){{const unsigned kk=load>>5,nn=load&31u,kval=k0+kk;float wval;{decode(t,k)} sw[load]=wval;}}__syncthreads();
    #pragma unroll
    for(unsigned ks=0;ks<64u;ks+=16u){{light_h8 b,br;
      #pragma unroll
      for(unsigned i=0;i<8u;++i){{const unsigned ki=ks+2u*i+parity;const float wf=sw[ki*32u+wn*16u+n];b[i]=(_Float16)wf;br[i]=(_Float16)(wf-(float)b[i]);}}
      #pragma unroll
      for(unsigned mb=0;mb<4u;++mb){{light_h8 a;
        #pragma unroll
        for(unsigned i=0;i<8u;++i){{const unsigned ki=ks+2u*i+parity;a[i]=x[(unsigned long long)((wm+8u*mb)*16u+m)*K+k0+ki];}}
        c[mb]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a,b,c[mb]);r[mb]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a,br,r[mb]);}}
    }}__syncthreads();}}
  #pragma unroll
  for(unsigned mb=0;mb<4u;++mb)for(unsigned i=0;i<8u;++i)out[(unsigned long long)((wm+8u*mb)*16u+2u*i+parity)*N+n0+wn*16u+n]=c[mb][i]+r[mb][i];
}}'''
            compensated.append((cname, csource, t, n, k))

dispatch = ['extern "C" light_status light_fixed_wmma_m512(float*out,const uint16_t*x,const void*w,uint32_t type,uint32_t n,uint32_t k,void*stream){']
for (n, k), types in signatures.items():
    for t in types:
        dispatch.append(f'if(type=={t}u&&n=={n}u&&k=={k}u){{hipLaunchKernelGGL(light_fixed_t{t}_n{n}_k{k},dim3({n//32}u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}}')
dispatch.append('return LIGHT_ERR_ARGUMENT;}')

comp_dispatch = ['extern "C" light_status light_fixed_wmma_compensated_m512(float*out,const uint16_t*x,const void*w,uint32_t type,uint32_t n,uint32_t k,void*stream){']
for name, _, tensor_type, n, k in compensated:
    comp_dispatch.append(f'if(type=={tensor_type}u&&n=={n}u&&k=={k}u){{hipLaunchKernelGGL({name},dim3({n//32}u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}}')
comp_dispatch.append('return LIGHT_ERR_ARGUMENT;}')

root = Path(__file__).resolve().parents[1]
fixed = root / "hip" / "fixed"
fixed.mkdir(exist_ok=True)
for old in fixed.glob("*.hip"):
    old.unlink()
for name, source, tensor_type in generated:
    includes = ('#include <hip/hip_runtime.h>\n'
                'typedef _Float16 light_h8 __attribute__((ext_vector_type(8)));\n'
                'typedef float light_f8 __attribute__((ext_vector_type(8)));\n')
    if tensor_type == 21:
        includes = '#include "../iq3s_codebook.inc"\n' + includes
    (fixed / f"{name}.hip").write_text(includes + source + "\n", encoding="utf-8")
for name, source, tensor_type, _, _ in compensated:
    includes = ('#include <hip/hip_runtime.h>\n'
                'typedef _Float16 light_h8 __attribute__((ext_vector_type(8)));\n'
                'typedef float light_f8 __attribute__((ext_vector_type(8)));\n')
    (fixed / f"{name}.hip").write_text(includes + source + "\n", encoding="utf-8")

decl = [f'extern "C" __global__ void {name}(float*,const uint16_t*,const unsigned char*);' for name, _, _ in generated]
decl += [f'extern "C" __global__ void {name}(float*,const uint16_t*,const unsigned char*);' for name, _, _, _, _ in compensated]
api = '#include "light_quant.h"\n#include <hip/hip_runtime.h>\n' + "\n".join(decl) + "\n" + "\n".join(dispatch + comp_dispatch) + "\n"
(root / "src" / "fixed_wmma_api.cpp").write_text(api, encoding="utf-8")
