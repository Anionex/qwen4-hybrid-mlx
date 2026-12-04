from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests,json
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
root=Path(__file__).resolve().parent / 'cache'
root.mkdir(exist_ok=True)
revisions={'body': '5bd475d476564d08547250ef48373f5faf387e62', 'aux': '1818a053e7a73515b84be7661dd628c4db7e375f'}
repos={'body':'unsloth/Qwen4-35B-A3B-MLX-4bit','aux':'mlx-community/Qwen4-35B-A3B-oQ4e-mtp'}
def session():
 s=requests.Session();s.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,status_forcelist=(429,500,502,503,504))));return s
def collect(item):
 label,repo=item; d=root/label;d.mkdir(exist_ok=True);s=session()
 r=s.get(f'https://huggingface.co/api/models/{repo}/revision/{revisions[label]}?blobs=true',timeout=30);r.raise_for_status();meta=r.json()
 (d/'repo.json').write_text(json.dumps(meta))
 (d/'ms-files.json').write_bytes((root.parent/'sources'/(label+'.json')).read_bytes())
 for name in ['config.json','model.safetensors.index.json','README.md']:
  r=s.get(f'https://huggingface.co/{repo}/resolve/{meta["sha"]}/{name}',timeout=45);r.raise_for_status();(d/name).write_bytes(r.content)
 print(label,meta['sha'],[(v['rfilename'],v.get('size')) for v in meta['siblings'] if 'safetensors' in v['rfilename']],flush=True)
if __name__=='__main__':
 with ThreadPoolExecutor(2) as t:list(t.map(collect,repos.items()))
