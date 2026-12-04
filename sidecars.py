from download import dst
from metadata import root,repos,session
from concurrent.futures import ThreadPoolExecutor
import hashlib,json
def copy(task):
 label,name=task; folder=root/label
 hf=next(x for x in json.loads((folder/'repo.json').read_text())['siblings'] if x['rfilename']==name)
 ms=next((x for x in json.loads((folder/'ms-files.json').read_text()) if x['Path']==name),None)
 url=(f"https://modelscope.cn/models/{repos[label]}/resolve/{ms['Revision']}/{name}" if ms else f"https://huggingface.co/{repos[label]}/resolve/{json.loads((folder/'repo.json').read_text())['sha']}/{name}")
 res=session().get(url,timeout=45);res.raise_for_status()
 v=res.content;sha=hashlib.sha256(v).hexdigest()
 assert (not ms or sha==ms['Sha256']) and len(v)==hf['size']
 if 'lfs' in hf:assert sha==hf['lfs']['sha256']
 else:assert hashlib.sha1(b'blob '+str(len(v)).encode()+b'\0'+v).hexdigest()==hf['blobId']
 (dst/name).write_bytes(v);return name,sha
tasks=[('body',name) for name in ('LICENSE','tokenizer.json','chat_template.jinja')]+[('aux',name) for name in ('encoding_qwen4.py','generation_config.json','preprocessor_config.json','processor_config.json','processing_qwen4.py','video_preprocessor_config.json','tokenization_qwen4.py','qwen4_detector.py','tiktoken.model','tokenizer_config.json')]
if __name__=='__main__':
 with ThreadPoolExecutor(4) as t: evidence=dict(t.map(copy,tasks))
 (root/'sidecar-hashes.json').write_text(json.dumps(evidence,indent=2))
