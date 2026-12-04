"""Bounded-memory native MLX reference for the graft, including on-demand Engram rows."""
import bisect, collections, gc, json, os, struct, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen4_exp import ModelConfig, VisionModel
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpDecoderLayer,Qwen4ExpGatedResidual,QSAKVCache,ArraysCache
from mlx_vlm.models.qwen4_exp.language import _create_qwen4_exp_attention_mask,_create_qwen3_5_ssm_mask
from mlx_vlm.speculative.drafters.qwen4_exp_mtp.config import Qwen4ExpMTPConfig
from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import Qwen4ExpMTPDraftModel
from download import dst,root
class Store:
 def __init__(self):
  self.raw=json.loads((dst/'config.json').read_text())
  self.cfg=ModelConfig.from_dict(self.raw);self.q=self.raw['quantization']
  # mlx-vlm 0.8.2 predates the public family name. Its native Qwen4 classes use the preview spelling.
  assert self.cfg.vision_config.model_type=='qwen4_moe_vision' and self.cfg.text_config.model_type=='qwen4_moe_text'
  self.cfg.vision_config.model_type='qwen4_exp_vision';self.cfg.text_config.model_type='qwen4_exp_text'
  self.meta={}
  for p in sorted(dst.glob('*.safetensors')):
   with p.open('rb') as f:
    n=struct.unpack('<Q',f.read(8))[0];hdr=json.loads(f.read(n))
   for k,v in hdr.items():
    if k!='__metadata__':self.meta[k]=(p,n+8+v['data_offsets'][0],v)
 def array(self,k):
  p,at,v=self.meta[k]
  kind={'BF16':'<u2','F32':'<f4','U32':'<u4','I64':'<i8','I32':'<i4'}[v['dtype']]
  return np.memmap(p,mode='r',offset=at,dtype=kind,shape=tuple(v['shape']))
 def tensor(self,k,rows=None):
  arr=self.array(k)
  x=mx.array(np.asarray(arr) if rows is None else arr[rows])
  return x.view(mx.bfloat16) if self.meta[k][2]['dtype']=='BF16' else x
 def lookup(self,path,ids):
  w,s,b=[self.tensor(path+'.'+k,ids) for k in ('weight','scales','biases')]
  q=self.q[path]
  return mx.dequantize(w,s,b,bits=q['bits'],group_size=q['group_size'])
 def bind(self,mod,prefix,ignore=''):
  names=[k for k in self.meta if k.startswith(prefix) and not(ignore and k.startswith(ignore))]
  def policy(p,m):return self.q.get(prefix+p,False) if hasattr(m,'to_quantized') else False
  nn.quantize(mod,class_predicate=policy)
  mod.load_weights([(k[len(prefix):],self.tensor(k)) for k in names],strict=True)
  return mod
class DiskRows(nn.Module):
 """Read packed affine rows for the requested global IDs; each cached row has 80 payload bytes."""
 def __init__(self,store):
  super().__init__();prefix='language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.'
  tables=[tuple(store.array(prefix+str(i)+'.'+field) for field in ('weight','scales','biases')) for i in range(128)]
  self.offsets=tuple(np.cumsum([0]+[a[0].shape[0] for a in tables]).tolist())
  object.__setattr__(self,'tables',tables);object.__setattr__(self,'read_rows',0)
 def __call__(self,ids):
  shape=ids.shape
  indices,inverse=np.unique(np.asarray(ids,dtype=np.int64).reshape(-1),return_inverse=True)
  if indices.size==0 or indices[0]<0 or indices[-1]>=self.offsets[-1]:raise ValueError('embedding row bounds')
  packed=[np.empty((indices.size,v.shape[1]),dtype=v.dtype) for v in self.tables[0]]
  which=np.searchsorted(self.offsets[1:],indices,side='right')
  for i in np.unique(which):
   positions=np.flatnonzero(which==i);local=indices[positions]-self.offsets[i]
   for a,m in zip(packed,self.tables[i]):a[positions]=m[local]
  object.__setattr__(self,'read_rows',self.read_rows+len(indices))
  w,s,b=map(mx.array,packed)
  unique=mx.dequantize(w,s.view(mx.bfloat16),b.view(mx.bfloat16),group_size=32,bits=4)
  return unique[mx.array(inverse.astype(np.int32))].reshape(*shape,128)

def head(st,x):
 q=st.q['language_model.lm_head']
 w,s,b=[st.tensor('language_model.lm_head.'+k) for k in ('weight','scales','biases')]
 return mx.quantized_matmul(x,w,s,b,transpose=True,group_size=q['group_size'],bits=q['bits'])
def forward(st,ids,vision_row=None,position_ids=None):
 cfg=st.cfg.text_config;tokens=mx.array(ids[None]);embed=st.lookup('language_model.model.embed_tokens',ids)[None]
 if vision_row is not None:
  places=np.flatnonzero(ids==st.cfg.image_token_id)
  if len(places)!=vision_row.shape[0] or not np.all(np.diff(places)==1):raise ValueError('image token count or layout')
  a,b=int(places[0]),int(places[-1])+1
  embed=mx.concatenate([embed[:,:a],vision_row[None],embed[:,b:]],axis=1)
 h=mx.tile(embed,(1,1,cfg.hc_count)); fa=_create_qwen4_exp_attention_mask(h,None);ssm=_create_qwen3_5_ssm_mask(h,None)
 for i in range(cfg.num_hidden_layers):
  prefix=f'language_model.model.layers.{i}.'
  layer=Qwen4ExpDecoderLayer(cfg,i);skip=''
  if 'ple' in layer:
   disk=DiskRows(st);layer.ple.ple_embedding.ngram_embedding=disk
   skip=prefix+'ple.ple_embedding.ngram_embedding.'
  st.bind(layer,prefix,skip)
  cache=ArraysCache(size=4 if "ple" in layer else 2) if layer.is_linear else QSAKVCache()
  h=layer(h,tokens,ssm if layer.is_linear else fa,cache,position_ids)
  mx.eval(h);del layer;gc.collect();mx.clear_cache()
 mixer=st.bind(Qwen4ExpGatedResidual(cfg,use_combine=False),'language_model.model.hyper_connection_mixer.')
 logits=head(st,mixer(h));mx.eval(logits)
 return h,logits,disk.read_rows
