"""Greedy, one-lane validation of Splash + the released native Qwen4 MTP head."""
import argparse
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
hybrid = here.parent


def read_exact(stream, length):
    data = stream.read(length)
    if len(data) != length:
        raise EOFError("truncated native MTP frame")
    return data

def serve(sock, ready=False):
    import numpy as np
    import mlx.core as mx
    sys.path[:0] = [str(hybrid), str(hybrid/"runtime")]
    from local_reference import Store
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.config import Qwen4ExpMTPConfig
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import Qwen4ExpMTPDraftModel
    mx.set_cache_limit(64 << 20)
    store = Store()
    model = store.bind(Qwen4ExpMTPDraftModel(Qwen4ExpMTPConfig(text_config=store.cfg.text_config)), "mtp.")
    path = "language_model.lm_head"
    q = store.q[path]
    w, s, b = [store.tensor(path+"."+k) for k in ("weight","scales","biases")]
    model._lm_head_fn = lambda h: mx.quantized_matmul(h,w,s,b,transpose=True,bits=q["bits"],group_size=q["group_size"])
    model._input_embed = lambda t: store.lookup("language_model.model.embed_tokens", np.asarray(t))
    if os.environ.get("SPLASH_MTP_FUSED") == "1":
        # Keep only mmap handles resident. Fault in the packed rows named by the
        # predictions, using one mapping per field for the life of the request.
        embed = "language_model.model.embed_tokens"
        eq = store.q[embed]
        weights, scales, biases = (store.array(embed+"."+k) for k in ("weight","scales","biases"))
        def embed_rows(tokens):
            ids = np.asarray(tokens)
            return mx.dequantize(mx.array(weights[ids]), mx.array(scales[ids]).view(mx.bfloat16),
                                 mx.array(biases[ids]).view(mx.bfloat16), bits=eq["bits"],group_size=eq["group_size"])
        model._input_embed = embed_rows
        model.fuse_inputs = mx.compile(model.fuse_inputs)
    model._cache = model.make_cache()
    if ready:
        sock.sendall(b"R")
    previous = None
    previous_bonus = None
    position = 0
    with sock.makefile("rb") as stream:
        while header := stream.read(20):
            if len(header) != 20:
                raise EOFError("incomplete MTP header")
            first, rows, bonus, count, new_position = struct.unpack("<5I",header)
            if first in (2,4):
                if first == 4:
                    if position != 0 or new_position <= rows: raise ValueError("invalid MTP cold tail")
                    # The head sees a cold prompt from the suffix. Use local RoPE and
                    # QSA block positions there; the verifier keeps absolute positions.
                    position = new_position-rows
                if not 1 <= rows <= 2048 or new_position != position+rows or count not in (0,1):
                    raise ValueError("invalid prefill chunk")
                ids = np.frombuffer(read_exact(stream,rows*4),"<u4")
                raw = np.frombuffer(read_exact(stream,rows*8192*4),"<f4").reshape(1,rows,8192)
                shifted = np.append(ids[1:],np.uint32(bonus)).astype(np.int32)
                for start in range(0,rows,128):
                    end = min(rows,start+128)
                    tokens = mx.array(shifted[None,start:end])
                    mixed, states = model._forward_tokens(tokens,mx.array(raw[:,start:end]).astype(mx.bfloat16),mx.int32)
                    mx.eval(mixed[:,-1:,:],states[:,-1:,:])
                if count:
                    model._set_seed_from_hidden(mixed[:,-1:,:],None,True)
                    model._seed_hidden = states[:,-1:,:]
                    mx.eval(model._seed_token,model._seed_hidden)
                    previous_bonus = bonus
                position = new_position
                sock.sendall(struct.pack("<I",position))
                continue
            if first == 3:
                if rows or new_position != position or previous_bonus != bonus or not 1 <= count <= 3 or model._seed_hidden is None:
                    raise ValueError("invalid first decode after incremental prefill")
                previous = model.draft_block(bonus,model._seed_hidden,None,count+1,None,greedy=True)
                sock.sendall(struct.pack(f"<{count}I",*previous[0].tolist()))
                continue
            if not 1 <= rows <= 2048 or not 1 <= count <= 3 or new_position != position+rows:
                raise ValueError("invalid native MTP request")
            ids = np.frombuffer(read_exact(stream, rows*4),"<u4").tolist()
            hidden = np.frombuffer(read_exact(stream, rows*8192*4),"<f4").reshape(1,rows,8192)
            hidden = mx.array(hidden).astype(mx.bfloat16)
            if first:
                if position: raise ValueError("duplicate prefill")
                model.prefill_from_target_hidden(mx.array([ids]), hidden, bonus, None, greedy=True)
            else:
                if previous is None or previous_bonus != ids[0] or previous[0,:rows-1].tolist() != ids[1:]:
                    raise ValueError("verified tokens and draft diverged on retained path")
                model.accept_verified_tokens(hidden, previous, rows-1, ids[1:]+[bonus], None, greedy=True)
            previous = model.draft_block(bonus, hidden[:,-1:,:], None, count+1, None, greedy=True)
            guesses = previous[0].tolist()
            if len(guesses) != count: raise ValueError("incorrect number of MTP proposals")
            previous_bonus, position = bonus, new_position
            sock.sendall(struct.pack(f"<{count}I", *guesses))

def main():
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, choices=range(-1,4), required=True)
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--expert-memory", default="968M")
    ap.add_argument("--prompt-ids",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--text", default="Write a Python function to count words in a string.")
    args = ap.parse_args()
    tokenizer = Tokenizer.from_file(str(Path(os.environ.get("QWEN4_MODEL", hybrid/"weights"))/"tokenizer.json"))
    prompt = f"<|im_start|>user\n{args.text}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    ids = tokenizer.encode(prompt,add_special_tokens=False).ids
    if args.prompt_ids: ids = json.loads(args.prompt_ids.read_text())
    bundles = list((Path(os.environ.get("SPLASH_DATA_DIR", hybrid/"splash-data"))/"models/.resolved").glob("*/model.json"))
    if len(bundles) != 1: raise RuntimeError("expected the installed local hybrid bundle")
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        (base/"prompt").write_bytes(struct.pack(f"<{len(ids)}I",*ids))
        parent, child = socket.socketpair()
        env = dict(os.environ,SPLASH_MTP_FD=str(child.fileno()), SPLASH_QWEN4_SHADER_DIR=str(hybrid/"decode-profile/strata-mapped/shaders"))
        cmd = [here/"build/splash-mtp",hybrid/"splash-subset/build/splash.metallib",bundles[0].parent,base/"prompt",base/"tokens",str(args.tokens),args.expert_memory,str(args.depth)]
        try:
            with subprocess.Popen(cmd, env=env, pass_fds=(child.fileno(),),stdout=subprocess.PIPE,text=True) as p:
                child.close()
                try:
                    if args.depth > 0:
                        # Load the head only once the target reaches its first verify step.
                        tag = parent.recv(1)
                        if tag == b"I": serve(parent,ready=True)
                        elif tag: raise ValueError("incorrect worker handshake")
                    stdout = p.stdout.read()
                    if p.wait() != 0: raise RuntimeError(f"Splash exited {p.returncode}")
                finally:
                    parent.close()
                    if p.poll() is None: p.terminate()
        finally:
            child.close()
            parent.close()
        result = [int(t) for t in (base/"tokens").read_text().split()]
        record = dict(depth=args.depth, head_window=os.environ.get("SPLASH_MTP_PREFILL_WINDOW","full"), expert_memory=args.expert_memory, prompt_ids=ids,
                      output_ids=result,text=tokenizer.decode(result), metrics=stdout.strip().splitlines()[-1])
        args.out.write_text(json.dumps(record,ensure_ascii=False,indent=2))
        print(record["metrics"],flush=True)
if __name__ == "__main__": main()
