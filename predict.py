"""Independent three-class predictions for AIGCTrustDetect 2027, Track 1."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import unicodedata

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "model.json").read_bytes())
EOS = 248044
PREFIX = "model.language_model."
TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b",
    "out_proj", "gate_proj", "up_proj", "down_proj",
]


def check_file(path, expected):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def verify(base, weights, full=False):
    for folder, key in ((weights, "adapters"), (base, "files")):
        for name, expected in SPEC[key].items():
            path = folder / name
            if not path.is_file():
                raise FileNotFoundError(path)
            if full or key == "adapters" or path.suffix != ".safetensors":
                check_file(path, expected)


def configure_kernels(moe):
    from fla.modules.causal_conv1d import causal_conv1d
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    def conv(hidden_states, weight, bias=None, activation=None, **kwargs):
        values, _ = causal_conv1d(
            hidden_states.transpose(1, 2), weight=weight, bias=bias, activation=activation
        )
        return values.transpose(1, 2)

    moe.torch_chunk_gated_delta_rule = chunk_gated_delta_rule
    moe.causal_conv1d_fn = conv


@torch.no_grad()
def load_tower(base, device):
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as moe

    if device.type == "cuda":
        configure_kernels(moe)
    cfg = json.loads((base / "config.json").read_bytes())["text_config"]
    config = moe.Qwen3_5MoeTextConfig(**cfg)
    config.use_cache = False
    config._attn_implementation = "sdpa"
    config._experts_implementation = "grouped_mm"
    if config.eos_token_id != EOS or config.hidden_size != 2048:
        raise ValueError("Unexpected text model configuration")
    with torch.device("meta"):
        net = moe.Qwen3_5MoeTextModel(config)
    net = net.to(dtype=torch.bfloat16)
    if device.type != "meta":
        net = net.to_empty(device=device)
        net.rotary_emb = moe.Qwen3_5MoeTextRotaryEmbedding(config).to(device)
    targets = dict(net.named_parameters())
    index = json.loads((base / "model.safetensors.index.json").read_bytes())["weight_map"]
    expected = {k.removeprefix(PREFIX) for k in index if k.startswith(PREFIX)}
    if set(targets) != expected:
        raise ValueError("Base weights and model structure differ")
    for shard in sorted(set(index.values())):
        if shard not in SPEC["files"]:
            raise ValueError("Unexpected base shard")
        with safe_open(base / shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                if not key.startswith(PREFIX):
                    continue
                name = key.removeprefix(PREFIX)
                expected.remove(name)
                dst = targets[name]
                entry = f.get_slice(key)
                if (index[key] != shard or entry.get_shape() != list(dst.shape)
                        or entry.get_dtype() not in ("BF16", "F32")):
                    raise ValueError(f"Unexpected tensor {name}")
                if device.type != "meta":
                    dst.copy_(f.get_tensor(key), non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    if expected:
        raise ValueError("Incomplete base weights")
    return net


def adapter(tower, rank, state, prefix):
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(tower, LoraConfig(
        r=rank, lora_alpha=2 * rank, target_modules=TARGETS, lora_dropout=0.0, bias="none"
    ))
    keys = {k.removeprefix(prefix) for k in state if k.startswith(prefix)}
    trainable = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if keys != set(trainable):
        raise ValueError(f"Incompatible adapter {prefix}")
    with torch.no_grad():
        for name, param in trainable.items():
            src = state[prefix + name]
            if param.shape != src.shape or param.dtype != src.dtype:
                raise ValueError(f"Incompatible parameter {name}")
            if not param.is_meta:
                param.copy_(src)
    return model


class DocumentHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mean = nn.LayerNorm(width)
        self.final = nn.LayerNorm(width)
        self.classifier = nn.Sequential(nn.Dropout(0.1), nn.Linear(width * 2, 3))

    def forward(self, hidden, sizes):
        last = hidden[torch.arange(len(hidden), device=hidden.device), sizes].float()
        valid = torch.arange(hidden.shape[1], device=hidden.device)[None, :] < sizes[:, None]
        summed = (hidden * valid.unsqueeze(-1)).sum(1, dtype=torch.float32)
        average = summed / sizes.clamp_min(1)[:, None]
        return self.classifier(torch.cat([self.mean(average), self.final(last)], dim=-1))


def load_model(base, weights, device):
    tower = load_tower(base, device)
    stages = load_file(weights / "anagram.safetensors")
    for name, rank in (("segment", 16), ("repeat2", 16), ("crops", 8)):
        tower = adapter(tower, rank, stages, name + ".backbone.").merge_and_unload()
    del stages
    paired = load_file(weights / "paired.safetensors")
    tower = adapter(tower, 16, paired, "backbone.")
    head = DocumentHead(tower.config.hidden_size)
    head.load_state_dict({k[5:]: v for k, v in paired.items() if k.startswith("head.")})
    if device.type != "meta":
        head.to(device)
    return tower.eval(), head.eval()


def encode(tokenizer, text, device):
    text = " ".join(unicodedata.normalize("NFC", text).split())
    tokens = tokenizer.encode(text, add_special_tokens=False).ids
    if not tokens:
        raise ValueError("Empty input text")
    n = len(tokens)
    width = ((n + 1 + 127) // 128) * 128
    ids = torch.tensor([tokens + [EOS] * (width - n)], dtype=torch.int32, device=device)
    return ids, torch.tensor([n], dtype=torch.int64, device=device)


@torch.inference_mode()
def predict_one(text, tokenizer, tower, head, device):
    ids, sizes = encode(tokenizer, text, device)
    hidden = tower(input_ids=ids, use_cache=False).last_hidden_state
    logits = head(hidden, sizes)[0]
    if logits.shape != (3,) or not torch.isfinite(logits).all():
        raise ValueError("Invalid document logits")
    return int(logits.argmax().item())


def records(path):
    rows = json.loads(path.read_bytes())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON array")
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or type(row.get("id")) not in (int, str)
                or not str(row["id"]).strip() or row["id"] in seen
                or not isinstance(row.get("text"), str) or not row["text"].strip()):
            raise ValueError("Each record needs a unique ID and nonempty text")
        seen.add(row["id"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=HERE / "weights")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-only", action="store_true",
                        help="Check all file digests and parameter shapes without a GPU")
    args = parser.parse_args()
    if not args.verify_only:
        if not args.input or not args.output:
            parser.error("--input and --output are required for inference")
        if args.output.exists():
            parser.error("Choose a new output path")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("Inference requires a CUDA GPU with BF16 support")
        rows = records(args.input)
    verify(args.base, args.weights, full=args.verify_only)
    tokenizer = Tokenizer.from_file(str(args.base / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    device = torch.device("meta" if args.verify_only else "cuda:0")
    tower, head = load_model(args.base, args.weights, device)
    if args.verify_only:
        print("Verified base, adapter and head digests and shapes.")
        return
    predictions = []
    for row in rows:
        label = predict_one(row["text"], tokenizer, tower, head, device)
        predictions.append({"id": row["id"], "label": label})
        if len(predictions) % 100 == 0:
            print(f"Scored {len(predictions)} of {len(rows)}", flush=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(predictions, out, ensure_ascii=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
