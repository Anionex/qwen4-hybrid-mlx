"""Verify all delivered files and preserve the hashes of the authenticated source revisions."""
import json
from collections import Counter

from assemble import read_header
from download import digest, dst
from metadata import root, repos


def read_json(path):
    return json.loads(path.read_text())


def main():
    index = read_json(dst / "model.safetensors.index.json")
    config = read_json(dst / "config.json")
    expected = set(index["weight_map"].values())
    if expected != {p.name for p in dst.glob("*.safetensors")}:
        raise ValueError("weight index and local shard set differ")
    evidence = {}
    for label in repos:
        folder = root / label
        ms = {row["Path"]: row for row in read_json(folder / "ms-files.json")}
        hf = {row["rfilename"]: row for row in read_json(folder / "repo.json")["siblings"]}
        for proof_path in sorted(folder.glob("*.proof.json")):
            name = proof_path.name.removesuffix(".proof.json")
            output = label + "-" + name
            proof = read_json(proof_path)
            assert proof["sha256"] == hf[name]["lfs"]["sha256"] == ms[name]["Sha256"]
            assert proof["modelscope_revision"] == ms[name]["Revision"]
            align_path = folder / (output + ".align.json")
            target = proof["output_sha256"]
            if label == "body":
                aligned = read_json(align_path)
                assert aligned["raw"] == target
                target = aligned["aligned"]
            measured = digest(dst / output)
            if measured != target:
                raise ValueError("SHA-256 mismatch for " + output)
            evidence[output] = dict(source_sha256=proof["sha256"], final_sha256=measured,
                                    final_bytes=(dst / output).stat().st_size,
                                    modelscope_revision=proof["modelscope_revision"])
    assert expected == set(evidence)
    if {k: v["final_sha256"] for k, v in evidence.items()} != read_json(root.parent / "sources/merged-sha256.json"):
        raise ValueError("merged weights differ from the reference checkpoint")
    sidecars = read_json(root / "sidecar-hashes.json")
    for name, sha in sidecars.items():
        if digest(dst / name) != sha:
            raise ValueError("sidecar SHA-256 mismatch for " + name)
    for name in ("config.json", "model.safetensors.index.json"):
        sidecars[name] = digest(dst / name)
    headers = {}
    for name in sorted(expected):
        headers.update(read_header(dst / name))
    quant = config["quantization"]
    policies = {path: q for path, q in quant.items() if isinstance(q, dict)}
    text = {path: q for path, q in policies.items() if path.startswith("language_model.model.layers.")}
    expert_down = {path for path in text if ".mlp.switch_mlp.down_proj" in path}
    attention = {path for path in text if ".self_attn." in path or ".linear_attn." in path}
    table = {path for path in text if ".ngram_embedding.shards." in path}
    assert len(expert_down) == 40 and all(text[path]["bits"] == 5 for path in expert_down)
    assert len(attention) == 200 and all(text[path]["bits"] == 8 for path in attention)
    assert policies["language_model.lm_head"]["bits"] == 8
    assert len(table) == 128 and all((text[path]["bits"], text[path]["group_size"]) == (4, 32) for path in table)
    vision = [d for k, d in headers.items() if k.startswith("vision_tower.")]
    mtp = [d for k, d in headers.items() if k.startswith("mtp.")]
    assert len(vision) == 333 and all(d["dtype"] == "BF16" for d in vision)
    assert len(mtp) == 76
    summary = dict(shards=evidence, sidecars=sidecars, tensors=len(headers),
                   quantized_modules=len(policies), five_bit_expert_down=len(expert_down),
                   eight_bit_attention=len(attention), lm_head_bits=8, g32_engram_tables=len(table),
                   vision_dtypes=dict(Counter(d["dtype"] for d in vision)),
                   mtp_dtypes=dict(Counter(d["dtype"] for d in mtp)))
    (root / "verified-files.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Verified", len(evidence), "shards,", len(sidecars), "configuration/processor files,",
          len(headers), "tensors and", len(policies), "quantization settings")


if __name__ == "__main__":
    main()
