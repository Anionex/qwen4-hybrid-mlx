"""Translate MLX-LM hyperconnection and RMSNorm storage into MLX-VLM's native layout."""
import json,struct,shutil,os
from pathlib import Path
import numpy as np
from download import dst,digest,root

folded=('q_layernorm.weight','k_layernorm.weight','q_norm.weight','k_norm.weight','hc_norm.weight','norm_key.weight','norm_query.weight','norm_conv.weight')
def original_cfg():
 return json.loads((root/'body/config.json').read_text())['text_config']

def center(f,v,base):
 a,b=v['data_offsets'];f.seek(base+a)
 raw=f.read(b-a)
 if v['dtype']=='BF16': x=(np.frombuffer(raw,'<u2').astype('<u4')<<16).view('<f4')
 elif v['dtype']=='F32':x=np.frombuffer(raw,'<f4')
 else: raise ValueError(v['dtype'])
 w=x-1
 if not np.array_equal(w+1,x):raise ValueError('centering changed the effective RMS weight')
 if v['dtype']=='BF16':
  bits=w.view('<u4')
  rounded=((bits+0x7fff+((bits>>16)&1))>>16).astype('<u2')
  recovered=(rounded.astype('<u4')<<16).view('<f4')+1
  if np.array_equal(x,recovered):return 'BF16',rounded.tobytes()
 return 'F32',w.astype('<f4').tobytes()

def align_file(src):
 proof=root/'body'/(src.name.removeprefix('body-')+'.proof.json')
 if not proof.is_file():return
 old=json.loads(proof.read_text())['output_sha256']
 status=proof.with_name(src.name+'.align.json')
 now=digest(src)
 if status.is_file():
  saved=json.loads(status.read_text())
  if saved['aligned']==now:return
 if now!=old:raise ValueError('unexpected source hash '+src.name)
 with src.open('rb') as f:
  n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n));base=n+8
  h.pop('__metadata__',None)
  rows=[];stats={'split':0,'centered':0,'centered_f32':0}
  streams=original_cfg()['hc_count']
  for k,v in sorted(h.items(),key=lambda item:item[1]['data_offsets'][0]):
   a,b=v['data_offsets']; shape=v['shape'];dt=v['dtype']
   if ('attn_hyper_connection.input_mix_weight_down.' in k or 'mlp_hyper_connection.input_mix_weight_down.' in k):
    assert len(shape)==2 and shape[0]==260 and streams==4
    p=shape[0]-streams; mid=a+(b-a)//shape[0]*p
    rows.append((k,dt,[p,*shape[1:]],a,mid,None))
    rows.append((k.replace('input_mix_weight_down.','block_inject_weight.'),dt,[streams,*shape[1:]],mid,b,None));stats['split']+=1
   elif k.endswith(folded):
    dt,data=center(f,v,base)
    rows.append((k,dt,shape,None,None,data));stats['centered']+=1;stats['centered_f32']+=dt=='F32'
   else:rows.append((k,dt,shape,a,b,None))
  header={'__metadata__':{'format':'mlx'}};off=0
  for k,dt,shape,a,b,data in rows:
   size=len(data) if data is not None else b-a
   assert k not in header;header[k]=dict(dtype=dt,shape=shape,data_offsets=[off,off+size]);off+=size
  encoded=json.dumps(header,separators=(',',':')).encode();encoded+=b' '*(-len(encoded)%8)
  tmp=src.with_suffix('.aligning')
  with tmp.open('wb') as g:
   g.write(struct.pack('<Q',len(encoded)));g.write(encoded)
   for k,dt,shape,a,b,data in rows:
    if data is not None:g.write(data);continue
    f.seek(base+a);left=b-a
    while left:
     block=f.read(min(4*2**20,left));assert block;g.write(block);left-=len(block)
  assert tmp.stat().st_size==off+8+len(encoded)
  stats.update(raw=old,aligned=digest(tmp))
  status.write_text(json.dumps(stats));tmp.replace(src)
  print(src.name,stats,flush=True)
if __name__=='__main__':
 for p in sorted(dst.glob('body-*.safetensors')):align_file(p)
