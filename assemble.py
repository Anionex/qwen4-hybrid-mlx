"""Construct a checked MLX-VLM index and per-module quantization map for both donors."""
from pathlib import Path
import json,struct,collections
from metadata import repos,root
from download import auxiliary,dst
from align import align_file
def read_header(p):
 with p.open('rb') as f:
  n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n))
 h.pop('__metadata__',None)
 end=0
 for k,v in sorted(h.items(),key=lambda kv:kv[1]['data_offsets'][0]):
  lo,hi=v['data_offsets'];assert lo==end and hi>=lo,(p,k)
  end=hi
 assert p.stat().st_size==8+n+end,p
 return h
def main():
 configs={l:json.loads((root/l/'config.json').read_text()) for l in repos}
 idx={l:json.loads((root/l/'model.safetensors.index.json').read_text())['weight_map'] for l in repos}
 sources={l:{k:v for k,v in m.items() if auxiliary(k)==(l=='aux')} for l,m in idx.items()}
 files={l:{l+'-'+v for v in m.values()} for l,m in sources.items()}
 assert set(p.name for p in dst.glob('*.safetensors'))==files['body']|files['aux']
 for n in sorted(files['body']):align_file(dst/n)
 m={};h={};quant={k:configs['body']['quantization'][k] for k in ('bits','group_size','mode')}
 size=0
 for label in ('body','aux'):
  for name in sorted(files[label]):
   header=read_header(dst/name)
   assert h.keys().isdisjoint(header)
   for k,d in header.items():
    m[k]=name;size+=d['data_offsets'][1]-d['data_offsets'][0]
    if k.endswith('.scales'):
     path=k[:-7];policy=path.removeprefix('language_model.') if label=='body' else path
     if label=='body':policy=policy.replace('.block_inject_weight','.input_mix_weight_down')
     cfg=configs[label]['quantization'];q=cfg.get(policy,{f:cfg[f] for f in ('bits','group_size','mode')})
     assert q['mode']=='affine';quant[path]=q
   h.update(header)
 expected={('language_model.'+k) for k in sources['body']}|set(sources['aux'])
 expected.update(k.replace('input_mix_weight_down','block_inject_weight') for k in list(expected) if 'hyper_connection.input_mix_weight_down.' in k and k.startswith('language_model.'))
 assert expected==set(h),(expected-set(h),set(h)-expected)
 # Compare logical module names and dimensions to the independent multimodal checkpoint.
 ref={}
 for p in (root/'aux').glob('*.header.json'):ref.update(json.loads(p.read_text()))
 ref.pop('__metadata__',None);missing=set(ref)-set(h);extra=set(h)-set(ref)
 assert not (missing or extra),(sorted(missing)[:10],sorted(extra)[:10])
 for path,q in quant.items():
  if not isinstance(q,dict):continue
  w,sc,bi=[h[path+'.'+s] for s in ('weight','scales','biases')]
  assert w['dtype']=='U32' and sc['dtype']==bi['dtype']=='BF16' and sc['shape']==bi['shape']
  assert w['shape'][:-1]==sc['shape'][:-1] and w['shape'][-1]*32==sc['shape'][-1]*q['group_size']*q['bits'],path
 for k,d in h.items():
  refshape=ref[k]['shape']
  if k.endswith('.weight') and k[:-7] in quant:
   path=k[:-7]; q=quant[path]; qref=configs['aux']['quantization'].get(path,configs['aux']['quantization'])
   assert d['shape'][:-1]==refshape[:-1] and d['shape'][-1]*qref['bits']==refshape[-1]*q['bits'],k
  elif not k.endswith(('.scales','.biases')):assert d['shape']==refshape,k
 cfg=dict(configs['aux']);cfg.update(quantization=quant,quantization_config=quant)
 (dst/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
 index={'metadata':{'total_size':size},'weight_map':dict(sorted(m.items()))}
 (dst/'model.safetensors.index.json').write_text(json.dumps(index,indent=2)+'\n')
 stats={'source_repositories':repos,'source_hf_revisions':{l:json.loads((root/l/'repo.json').read_text())['sha'] for l in repos},'source_shards':{l:[json.loads(p.read_text())|{'file':p.name.removesuffix('.proof.json')} for p in sorted((root/l).glob('*.proof.json'))] for l in repos},'tensors':len(m),'bytes':size,'quantized_modules':len(quant)-3,'components':dict(collections.Counter('vision' if k.startswith('vision_tower.') else 'mtp' if k.startswith('mtp.') else 'engram' if '.ple.' in k else 'body' for k in m))}
 (root/'verified-layout.json').write_text(json.dumps(stats,indent=2)+'\n')
 print(stats['tensors'],stats['bytes'],stats['components'])
if __name__=='__main__':main()
