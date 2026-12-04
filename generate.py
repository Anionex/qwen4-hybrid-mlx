"""Low-memory greedy reference inference on the merged checkpoint."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parent / "weights")
    parser.add_argument("--max-tokens", type=int, default=16)
    args = parser.parse_args()
    if args.max_tokens < 1 or not (args.model / "model.safetensors.index.json").is_file():
        parser.error("supply a merged --model directory and a positive --max-tokens")
    os.environ["QWEN4_MODEL"] = str(args.model.resolve())

    import mlx.core as mx
    import numpy as np
    from transformers import PreTrainedTokenizerFast
    from local_reference import Store, forward
    import json

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(args.model / "tokenizer.json"))
    tokenizer.chat_template = (args.model / "chat_template.jinja").read_text()
    history = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}], add_generation_prompt=True,
        enable_thinking=False, tokenize=True, return_dict=False,
    )
    eos = json.loads((args.model / "generation_config.json").read_text())["eos_token_id"]
    stops = {eos} if isinstance(eos, int) else set(eos)
    mx.set_cache_limit(96 << 20)
    store = Store()
    output = []
    for _ in range(args.max_tokens):
        _, logits, _ = forward(store, np.array(history, dtype=np.int32))
        token = mx.argmax(logits[0, -1]).item()
        if token in stops:
            break
        history.append(token)
        output.append(token)
    print(tokenizer.decode(output))


if __name__ == "__main__":
    main()
