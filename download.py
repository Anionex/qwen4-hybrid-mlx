"""Fetch and authenticate source shards one at a time, preserving selected tensors byte for byte."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import fcntl,hashlib,json,os,shutil,struct,sys,time,threading
from metadata import root,repos,session

dst=Path(os.getenv('QWEN4_MODEL',root.parent/'weights')).expanduser().resolve()
dst.mkdir(parents=True,exist_ok=True)
chunk=32*2**20
tls=threading.local()
def client():
 if not hasattr(tls,'session'):tls.session=session()
 return tls.session
def digest(path):
 with path.open('rb') as f:
  if sys.platform=='darwin':
   fcntl.fcntl(f.fileno(),fcntl.F_NOCACHE,1)
  return hashlib.file_digest(f,'sha256').hexdigest()
def http_part(url,fd,start,end,total):
 for attempt in range(5):
  try:
   query=f'?splash_part={start}-{end}-{attempt}'
   with client().get(url+query,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},stream=True,timeout=(15,75)) as r:
    r.raise_for_status()
    if r.status_code!=206 or r.headers.get('Content-Range','').lower()!=f'bytes {start}-{end}/{total}':
     raise ValueError((r.status_code,r.headers.get('Content-Range')))
    i=start
    for data in r.iter_content(1024**2):
     if i+len(data)>end+1:raise ValueError('excess bytes')
     mv=memoryview(data)
     while mv:
      wrote=os.pwrite(fd,mv,i);i+=wrote;mv=mv[wrote:]
    if i!=end+1:raise ValueError('truncated range')
   return start
  except Exception:
   if attempt==4:raise
   time.sleep(1+attempt)
def fetch(label,entry,reference):
 n=entry['Path']; size=entry['Size'];sha=reference['lfs']['sha256']
 assert size==reference['size'] and sha==entry['Sha256']
 url=f"https://modelscope.cn/models/{repos[label]}/resolve/{entry['Revision']}/{n}"
 stage=root/(label+'-'+n+'.partial'); progress=stage.with_suffix('.chunks')
 if not stage.exists():progress.unlink(missing_ok=True)
 done={int(k) for k in progress.read_text().splitlines()} if progress.exists() else set()
 fd=os.open(stage,os.O_RDWR|os.O_CREAT,0o644)
 try:
  with ThreadPoolExecutor(8) as t,progress.open('a') as log:
   jobs=[t.submit(http_part,url,fd,i,min(size,i+chunk)-1,size) for i in range(0,size,chunk) if i not in done]
   for f in as_completed(jobs):
    start=f.result();print(start,file=log,flush=True);done.add(start)
    if len(done)%32==0:print(label,n,round(len(done)*chunk/2**30,1),'GiB fetched',flush=True)
 finally:os.close(fd)
 if stage.stat().st_size!=size or digest(stage)!=sha:
  progress.unlink(missing_ok=True);raise RuntimeError('SHA-256 mismatch: '+n)
 return stage,progress
def auxiliary(name):return name.startswith(('mtp.','vision_tower.')) or '.ple.' in name
def export(path,output,keys,label):
 with path.open('rb') as f:
  n=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(n))
  selected=sorted(keys,key=lambda k:header[k]['data_offsets'][0]); new={'__metadata__':{'format':'mlx'}};offset=0
  for k in selected:
   v=header[k];a,b=v['data_offsets']; name='language_model.'+k if label=='body' else k
   new[name]=dict(dtype=v['dtype'],shape=v['shape'],data_offsets=[offset,offset+b-a]);offset+=b-a
  h=json.dumps(new,separators=(',',':')).encode();h+=b' '*(-len(h)%8)
  part=output.with_suffix('.writing')
  with part.open('wb') as g:
   g.write(struct.pack('<Q',len(h)));g.write(h)
   for k in selected:
    a,b=header[k]['data_offsets'];f.seek(8+n+a)
    while a<b:
     buf=f.read(min(b-a,4*2**20))
     if not buf:raise EOFError(k)
     g.write(buf);a+=len(buf)
  assert part.stat().st_size==8+len(h)+offset
  part.replace(output)
def main():
 for label in repos:
  base=root/label
  ms={v['Path']:v for v in json.loads((base/'ms-files.json').read_text())}
  hf={v['rfilename']:v for v in json.loads((base/'repo.json').read_text())['siblings']}
  idx=json.loads((base/'model.safetensors.index.json').read_text())['weight_map']
  by={}
  for k,n in idx.items():
   if auxiliary(k)==(label=='aux'):by.setdefault(n,[]).append(k)
  for n,keys in sorted(by.items()):
   out=dst/(label+'-'+n); proof=base/(n+'.proof.json')
   if out.is_file() and proof.is_file():
    allowed={json.loads(proof.read_text())['output_sha256']}
    aligned=base/(out.name+'.align.json')
    if aligned.exists():allowed.add(json.loads(aligned.read_text())['aligned'])
    if digest(out) in allowed:continue
   if shutil.disk_usage(dst).free<2*ms[n]['Size']+2*2**30: raise RuntimeError('insufficient staging space: '+n)
   print('start',label,n,len(keys),'tensors',flush=True)
   source,state=fetch(label,ms[n],hf[n]);export(source,out,keys,label)
   proof.write_text(json.dumps(dict(modelscope_revision=ms[n]['Revision'],sha256=hf[n]['lfs']['sha256'],output_sha256=digest(out),tensors=len(keys),size=out.stat().st_size)))
   source.unlink();state.unlink();print('verified',label,n,out.stat().st_size,flush=True)
if __name__=='__main__':main()
