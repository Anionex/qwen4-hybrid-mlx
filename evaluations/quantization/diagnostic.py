"""Single-expert controls: float contraction, published weights, or no imatrix."""
import json
import numpy as np
import compare as m
import ranges as r
import os
out=[]
for idx in (2,3):
    layer,gn,sn,_=m.specs[idx]
    expert=67
    name=f'blk.{layer}.{gn}.weight';shape,t,offset=m.g['tensors'][name];w,h,_=shape
    src=f'model.language_model.layers.{layer}.{sn}'
    shard=r.index()[src];base,headers=r.safeheader(shard)
    v=headers[src];source_offset=base+v['data_offsets'][0]+expert*v['shape'][1]*w*2
    x=(np.frombuffer(m.fetch(r.bf16+shard,source_offset,h*w*2),'<u2').astype(np.uint32)<<16).view(np.float32)
    rb=m.lib.ggml_row_size(t,w); bb=m.lib.ggml_row_size(t,m.lib.ggml_blck_size(t))
    ref=np.frombuffer(m.fetch(r.quant_url,m.g['base']+offset+expert*h*rb,h*rb),np.uint8).reshape(-1,bb)
    sums=m.weights(name,'in_sum2').reshape(-1,w);counts=m.weights(name,'counts').reshape(-1)
    for kind,weights in [('official',sums[expert]/counts[expert]),('no-imatrix',None),('raw-sum2',sums[expert])]:
        dst=np.empty_like(ref)
        done=m.lib.ggml_quantize_chunk(t,x.ctypes.data,dst.ctypes.data,0,h,w,weights.ctypes.data if weights is not None else None)
        assert done==dst.size
        same=dst==ref
        out.append(dict(name=name,expert=expert,variant=kind,same_blocks=int(same.all(axis=1).sum()),blocks=len(ref),same_bytes=int(same.sum()),bytes=ref.size))
print(json.dumps(out,indent=2))
