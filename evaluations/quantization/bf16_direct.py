"""Rebuild the BF16-direct experiment from its pinned, hash-checked byte ranges."""
import argparse
import gzip
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np

from ranges import part

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from edit_openuncensored import convert, targets

SOURCE = 'https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/resolve/15ce532f46dc7bf6a542b48f87fc869454c16046/'

def plan_blocks(plan):
    modules = {target[0]:target for target in plan}
    with gzip.open(HERE/'direct-blocks.jsonl.gz','rt') as f:
        records = [json.loads(line) for line in f]
    jobs = []
    covered = {name:0 for name in modules}
    for r in records:
        name = r['key'].removesuffix('.weight').replace('model.language_model.', 'language_model.model.').replace('.experts.', '.switch_mlp.')
        target = modules[name]
        weight, scales, _ = target[-1]
        width = scales.shape[-1] * target[3]['group_size']
        shape = (r['count'], weight.shape[-2], width)
        assert r['first'] == covered[name] and r['count'] in (1,8)
        assert np.prod(shape)*2 == r['source_bytes']
        covered[name] += r['count']
        jobs.append((r,target,shape))
    assert len(jobs)==884 and all(covered[k]==t[-1][0].experts for k,t in modules.items())
    return jobs

def process(job, stage=None):
    r,target,shape = job
    data = part(SOURCE+r['source_shard'], r['source_offset'], r['source_bytes'])
    if hashlib.sha256(data).hexdigest()!=r['sha']:
        raise ValueError(f"Unexpected BF16 source bytes for {r['key']} at {r['first']}")
    x = mx.array(np.frombuffer(data,dtype='<u2').reshape(shape)).view(mx.bfloat16)
    weight,scales,biases = mx.quantize(x.astype(mx.float32), **target[3], stream=mx.cpu)
    arrays = (weight,scales.astype(mx.bfloat16).view(mx.uint16),biases.astype(mx.bfloat16).view(mx.uint16))
    for array,tensor,digest in zip(arrays,target[-1],r['written'],strict=True):
        blob = np.asarray(array).tobytes()
        if len(blob)!=shape[0]*tensor.stride or hashlib.sha256(blob).hexdigest()!=digest:
            raise ValueError(f"Requantization differs for {r['key']} at {r['first']}")
        if stage is not None:
            offset = tensor.offset+r['first']*tensor.stride
            with (stage/tensor.path.name).open('r+b',buffering=0) as f:
                if os.pwrite(f.fileno(),blob,offset)!=len(blob) or os.pread(f.fileno(),len(blob),offset)!=blob:
                    raise OSError("Incomplete block write")

def write_direct(stage,plan):
    jobs = plan_blocks(plan)
    with ThreadPoolExecutor(4) as pool:
        for i,_ in enumerate(pool.map(lambda job:process(job,stage),jobs),1):
            if i%32==0: print(f'{i}/{len(jobs)} blocks',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True,help='original merged Hybrid weights')
    parser.add_argument('--edit',type=Path,required=True,help='the pinned edit.safetensors used to identify the 78 modules')
    parser.add_argument('--output',type=Path,help='new directory; omit to verify one source block per projector type')
    args=parser.parse_args()
    model=args.model.expanduser().resolve()
    edit=args.edit.expanduser().resolve()
    mx.set_default_device(mx.cpu)
    if args.output:
        convert(model,edit,args.output.expanduser().absolute(),write_tensors=write_direct)
    else:
        checked=set()
        for job in plan_blocks(targets(model,edit)):
            kind=tuple(job[1][0].split('.')[-2:])
            if kind not in checked:
                process(job)
                checked.add(kind)
        print(f'Verified {len(checked)} source blocks and their packed outputs')
