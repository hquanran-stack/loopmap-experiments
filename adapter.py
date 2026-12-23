import torch
from torch import nn
from torch.nn import functional as F


class LowRank(nn.Module):
    def __init__(self, base, r):
        super().__init__()
        self.base = base
        self.in_features, self.out_features = (
            base.in_features,
            base.out_features,
        )
        self.A = nn.Parameter(base.weight.new_empty(r, base.in_features))
        self.B = nn.Parameter(base.weight.new_zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=5**0.5)
        self.scale = 2.0  # alpha = 2r

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


def attach(m, r, layers):
    m.requires_grad_(False)
    m.token_fusion.requires_grad_(True)
    for stack in (m.aggregator.frame_blocks, m.aggregator.inter_frame_blocks):
        assert 1 <= layers <= len(stack)
        for block in stack[-layers:]:
            for name in ("qkv", "proj"):
                setattr(block.attn, name, LowRank(getattr(block.attn, name), r))


def state(m):
    if m.camera_token.requires_grad:
        return m.state_dict()
    return {n: p.detach() for n, p in m.named_parameters() if p.requires_grad}


def restore(m, w):
    if set(w) != set(state(m)):
        raise ValueError("Checkpoint keys do not match this configuration")
    m.load_state_dict(w, strict=m.camera_token.requires_grad)


@torch.no_grad()
def merge(m):
    for stack in (m.aggregator.frame_blocks, m.aggregator.inter_frame_blocks):
        for block in stack:
            for name in ("qkv", "proj"):
                layer = getattr(block.attn, name)
                if isinstance(layer, LowRank):
                    layer.base.weight.addmm_(
                        layer.B, layer.A, alpha=layer.scale
                    )
                    setattr(block.attn, name, layer.base)
    return m
