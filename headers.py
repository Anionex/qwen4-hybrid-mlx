from metadata import root,repos,session
from concurrent.futures import ThreadPoolExecutor
import json,struct
def load(job):
 l,r,item=job;n=item['Path']; target=root/l/(n+'.header.json')
 if target.exists():return
 size=item['Size'];b=512*1024
 u=f"https://modelscope.cn/models/{r}/resolve/{item['Revision']}/{n}?splash_header={b}"
 with session().get(u,headers={'Range':f'bytes=0-{b-1}','Accept-Encoding':'identity'},stream=True,timeout=(15,45)) as res:
  res.raise_for_status()
  if res.headers.get('Content-Range')!=f'bytes 0-{b-1}/{size}':raise ValueError('invalid header range')
  length=struct.unpack('<Q',res.raw.read(8))[0];assert length<b-8; h=json.loads(res.raw.read(length))
 target.write_text(json.dumps(h))
jobs=[(l,r,i) for l,r in repos.items() for i in json.loads((root/l/'ms-files.json').read_text()) if i['Path'].endswith('.safetensors')]
with ThreadPoolExecutor(5) as t:list(t.map(load,jobs))
