"""Read pinned remote GGUF and safetensors data using checked HTTP ranges."""
import functools
import json
from pathlib import Path
import struct
import threading
import time
import requests

root = Path(__file__).resolve().parent
gguf = 'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/'
bf16 = 'https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/849378c8db0d4537b7c6731738147378729d8920/'
quant_url = gguf + 'UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
im_url = gguf + 'imatrix_unsloth.gguf_file'
local = threading.local()

def part(url, pos, size):
    if not hasattr(local,'session'):
        local.session=requests.Session()
    end = pos+size-1
    for attempt in range(4):
        try:
            with local.session.get(url+f'?blankctl={pos}-{end}', headers={'Range':f'bytes={pos}-{end}', 'Accept-Encoding':'identity'},stream=True,timeout=(12,60)) as r:
                r.raise_for_status()
                if r.status_code!=206 or not r.headers['Content-Range'].startswith(f'bytes {pos}-{end}/'):
                    raise ValueError('Unexpected range '+str(r.headers.get('Content-Range')))
                data=r.raw.read(size+1)
                if len(data)!=size:raise OSError('Short range')
                return data
        except (requests.RequestException,OSError,requests.packages.urllib3.exceptions.HTTPError):
            if attempt==3:raise
            time.sleep(1+attempt)

def layout(url, label):
    cache=root/(label+'-layout.json')
    if cache.exists():
        d=json.loads(cache.read_text()); assert d['url']==url;return d
    size=262144 if url==im_url else 1024*1024
    page=-1; blob=b''; pos=0
    def read(n):
        nonlocal page,blob,pos
        p,k=divmod(pos,size)
        if p!=page:
            blob=part(url,p*size,size);page=p
        if k+n>size:
            left=size-k
            return read(left)+read(n-left)
        pos+=n
        return blob[k:k+n]
    def u(fmt):return struct.unpack('<'+fmt,read(struct.calcsize('<'+fmt)))[0]
    def string():return read(u('Q')).decode()
    types=['B','b','H','h','I','i','f','?','','','Q','q','d']
    def value(t,keep=True):
        nonlocal pos
        if t==9:
            st,n=u('I'),u('Q')
            if st not in (8,9):
                pos+=n*struct.calcsize('<'+types[st]);return
            for _ in range(n):value(st,False)
        elif t==8:
            n=u('Q')
            if keep:return read(n).decode()
            pos+=n
        else:return u(types[t])
    assert read(4)==b'GGUF' and u('I')==3
    nt,nk=u('Q'),u('Q')
    meta={}
    for _ in range(nk):
        k=string();v=value(u('I'),keep=not k.startswith('tokenizer.'))
        if k.startswith(('general.','quantize.','split.','imatrix.')):meta[k]=v
    tensors={}
    for _ in range(nt):
        k=string();shape=[u('Q') for _ in range(u('I'))]
        tensors[k]=[shape,u('I'),u('Q')]
    align=meta.get('general.alignment',32)
    d=dict(url=url,base=(pos+align-1)//align*align,meta=meta,tensors=tensors)
    cache.write_text(json.dumps(d))
    return d

@functools.cache
def index():
    r=requests.get(bf16+'model.safetensors.index.json',timeout=20);r.raise_for_status()
    return r.json()['weight_map']

@functools.cache
def safeheader(shard):
    url=bf16+shard
    n=struct.unpack('<Q',part(url,0,8))[0];assert n<10**7
    return n+8,json.loads(part(url,8,n))

if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as pool:
        g,i=list(pool.map(lambda q:layout(*q),[(quant_url,'gguf'),(im_url,'imatrix')]))
    for d in (g,i):
        print(d['base'],d['meta'],[(k,v[:2]) for k,v in d['tensors'].items() if k.startswith('blk.1.')][:60])
    print([k for k in index() if '.layers.1.' in k][:45])
