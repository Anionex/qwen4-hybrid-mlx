"""Zero-edit quantization of selected original checkpoint data, compared to UD-Q4_K_M payloads."""
import ctypes as c
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import math
import os
import numpy as np
import ranges as r

specs = [
    (1, 'ffn_down_shexp', 'mlp.shared_expert.down_proj.weight', None),
    (3, 'attn_output', 'self_attn.o_proj.weight', None),
    (1, 'ffn_down_exps', 'mlp.experts.down_proj', None),
    (10, 'ffn_gate_exps', 'mlp.experts.gate_up_proj', [0,67,255]),
]
root = Path(__file__).resolve().parent
libpath=Path(os.getenv('BLANK_GGML_LIBRARY') or 'libggml-base.dylib')
lib=c.CDLL(str(libpath))
lib.ggml_quantize_chunk.argtypes=[c.c_int,c.c_void_p,c.c_void_p,c.c_int64,c.c_int64,c.c_int64,c.c_void_p]
lib.ggml_quantize_chunk.restype=c.c_size_t
lib.ggml_row_size.argtypes=[c.c_int,c.c_int64]
lib.ggml_row_size.restype=c.c_size_t
lib.ggml_blck_size.argtypes=[c.c_int]
lib.ggml_blck_size.restype=c.c_int64
lib.ggml_type_name.argtypes=[c.c_int]
lib.ggml_type_name.restype=c.c_char_p
g=r.layout(r.quant_url,'gguf'); im=r.layout(r.im_url,'imatrix')

def fetch(url,off,size):
    # Cache each exact range for retries and alternate quantizer builds.
    key=hashlib.sha256(f'{url}:{off}:{size}'.encode()).hexdigest()
    folder=root/'range-cache'
    folder.mkdir(exist_ok=True)
    p=folder/key
    if not p.exists():
        raw=r.part(url,off,size)
        tmp=p.with_suffix('.'+str(os.getpid())+'.tmp')
        tmp.write_bytes(raw);tmp.replace(p)
    raw=p.read_bytes()
    assert len(raw)==size
    return raw

def weights(name,part):
    shape,t,off=im['tensors'][name+'.'+part];assert t==0
    return np.frombuffer(fetch(r.im_url,im['base']+off,4*math.prod(shape)),dtype='<f4').reshape(tuple(reversed(shape)))

def compare(spec):
    layer,tname,bname,selected=spec
    name=f'blk.{layer}.{tname}.weight'; hf=f'model.language_model.layers.{layer}.{bname}'
    shape,t,offset=g['tensors'][name];width,height=shape[:2];experts=shape[2] if len(shape)==3 else 1
    shard=r.index()[hf];base,header=r.safeheader(shard)
    desc=header[hf];lo,hi=desc['data_offsets']
    src_width=height*(2 if bname.endswith('gate_up_proj') else 1)
    expect=([experts] if len(shape)==3 else [])+[src_width,width]
    assert desc['dtype']=='BF16' and desc['shape']==expect and hi-lo==2*math.prod(expect)
    nrowbytes=lib.ggml_row_size(t,width)
    block=lib.ggml_blck_size(t)
    bbytes=lib.ggml_row_size(t,block)
    sums=weights(name,'in_sum2').reshape(experts,width)
    counts=weights(name,'counts').reshape(experts)
    assert (counts>0).all() and np.isfinite(sums).all()
    # Non-legacy GGUF imatrix normalization in tools/quantize/quantize.cpp.
    imat=np.ascontiguousarray(sums/counts[:,None],dtype=np.float32)
    assert np.array_equal(counts.astype('int64').astype('float32'),counts)
    take=selected or list(range(experts))
    # Each routed task handles up to four complete experts; split gate/up at each expert.
    batch=1 if selected else 4
    jobs=[take[i:i+batch] for i in range(0,len(take),batch)]
    def one(ids):
        first=ids[0];n=len(ids)
        assert ids==list(range(first,first+n))
        src=fetch(r.bf16+shard,base+lo+2*first*src_width*width,2*n*height*width)
        ref=fetch(r.quant_url,g['base']+offset+first*height*nrowbytes,n*height*nrowbytes)
        f=(np.frombuffer(src,'<u2').astype(np.uint32)<<16).view('<f4').reshape(n,height,width)
        dst=np.empty((n,height*nrowbytes),dtype=np.uint8)
        for k,expert in enumerate(ids):
            size=lib.ggml_quantize_chunk(t,f[k].ctypes.data,dst[k].ctypes.data,0,height,width,imat[expert].ctypes.data)
            assert size==height*nrowbytes
        same=dst.reshape(-1,bbytes)==np.frombuffer(ref,'u1').reshape(-1,bbytes)
        return dict(source=src,reference=ref,computed=dst.tobytes(),samebytes=int(same.sum()),sameblocks=int(same.all(axis=1).sum()),blocks=same.shape[0])
    totals=dict(bytes=0,source_bytes=0,samebytes=0,sameblocks=0,blocks=0)
    hashes={k:hashlib.sha256() for k in ('source','reference','computed')}
    # Consume in tensor order; bound the number of completed ranges kept in memory.
    with ThreadPoolExecutor(4) as pool:
        for start in range(0,len(jobs),8):
            for res in pool.map(one,jobs[start:start+8]):
                for k,h in hashes.items():h.update(res[k])
                for k in ('samebytes','sameblocks','blocks'):totals[k]+=res[k]
                totals['source_bytes']+=len(res['source']);totals['bytes']+=len(res['reference'])
            if len(jobs)>8:print(name,min(start+8,len(jobs)),'/',len(jobs),flush=True)
    return dict(name=name,source_key=hf,layout=shape,quant_type=lib.ggml_type_name(t).decode(),experts=selected or 'all',
                **totals,sha256={k:h.hexdigest() for k,h in hashes.items()})

if __name__=='__main__':
    import sys
    results=[]
    for spec in specs:
        d=compare(spec)
        print(json.dumps(d),flush=True)
        results.append(d)
        (root/(sys.argv[1] if len(sys.argv)>1 else 'local-results.json')).write_text(json.dumps(results,indent=2)+'\n')
