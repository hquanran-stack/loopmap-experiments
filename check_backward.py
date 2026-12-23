"""Memory-limited CUDA path test only. No parameter update."""

import numpy as np
import torch
from train import load, window, build, metric

m = build("cuda").train()
norms = {}


def hook(name):
    def record(p):
        norms[name] = p.grad.detach().norm()
        p.grad = None

    return record


for name, p in m.named_parameters():
    p.register_post_accumulate_grad_hook(hook(name))
b = window(load("1_desk"), np.random.default_rng(99), 4, "cuda", 384)
loss, v = metric(m, b, 4)
print("K4", v)
loss.backward()
assert set(norms) == set(dict(m.named_parameters()))
for module in [
    "image_encoder",
    "aggregator",
    "token_fusion",
    "camera_head",
    "dense_head",
]:
    g = torch.stack(
        [v for n, v in norms.items() if n.startswith(module)]
    ).norm()
    assert torch.isfinite(g) and g > 0
    print(module, g.item())
print(
    "CUDA backward OK",
    len(norms),
    "peak GiB without optimizer",
    torch.cuda.max_memory_allocated() / 2**30,
)
