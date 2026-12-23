"""Merge the selected LoRA and token fusion into the initial LoopMap on CPU."""

import argparse, json
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from train import build
from adapter import attach, restore, merge

p = argparse.ArgumentParser()
p.add_argument("folder", nargs="?", type=Path, default=Path("results/lora"))
p.add_argument("--which", choices=["best", "final"], default="best")
args = p.parse_args()
cfg = json.loads((args.folder / "config.json").read_text())
assert cfg["mode"] == "lora"
m = build("cpu").eval()
before = set(m.state_dict())
attach(m, cfg["rank"], cfg["layers"])
restore(m, load_file(args.folder / (args.which + ".safetensors")))
with torch.no_grad():
    x = torch.rand(3, m.aggregator.frame_blocks[-1].attn.qkv.base.in_features)
    y = m.aggregator.frame_blocks[-1].attn.qkv(x)
    merge(m)
    torch.testing.assert_close(
        m.aggregator.frame_blocks[-1].attn.qkv(x), y, rtol=1e-4, atol=2e-5
    )
assert set(m.state_dict()) == before
dst = args.folder / ("merged-" + args.which + ".safetensors")
save_file(m.state_dict(), dst)
print(dst)
