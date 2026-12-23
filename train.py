import adapter

"""Single-device LoopMap fine-tuning with a detached recurrent state."""

import argparse, json, math, os, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file, save_file
from loopmap import LoopMap
from loopmap.models.layers.block import SelfAttentionBlock
from loopmap.utils.camera import quat_to_mat

TRAIN = [
    "1_desk",
    "1_plant",
    "1_room",
    "1_rpy",
    "1_360",
    "3_cabinet",
    "3_structure_texture_near",
]
VAL = ["1_xyz"]
TEST = ["1_desk2"]


def load(name):
    return [
        np.load(Path("data") / name / (k + ".npy"), mmap_mode="r")
        for k in ["x", "z", "C", "times"]
    ]


def window(data, rng, n, device, size):
    x, z, C, t = data
    for _ in range(160):
        step = int(rng.integers(2, 12))
        start = rng.integers(0, len(x) - (n - 1) * step)
        ix = start + np.arange(n) * step
        if np.diff(t[ix, 0]).max() < 0.8:
            break
    else:
        raise RuntimeError("No continuous window")
    if rng.random() < 0.5:
        ix = ix[::-1]
    T = np.linalg.inv(C[ix]) @ C[ix[0]]
    X = torch.tensor(x[ix], device=device).permute(0, 3, 1, 2).float() / 255
    Z = torch.tensor(z[ix].astype("f"), device=device) / 5000
    if size != 384:
        hw = (size * 3 // 4, size)
        X = F.interpolate(
            X, hw, mode="bilinear", align_corners=False, antialias=True
        )
        Z = F.interpolate(Z[:, None], hw, mode="nearest-exact")[:, 0]
    return X[None].contiguous(), Z[None], torch.tensor(T[None], device=device)


def wrap(fn):
    def call(*a, **kw):
        if not torch.is_grad_enabled():
            return fn(*a, **kw)
        return checkpoint(fn, *a, use_reentrant=False, **kw)

    return call


def build(device):
    m = LoopMap()
    m.load_state_dict(
        load_file("weights/start.safetensors"), strict=True, assign=True
    )
    m = m.to(device).requires_grad_(True)
    for layer in m.modules():
        if isinstance(layer, SelfAttentionBlock):
            layer.forward = wrap(layer.forward)
    return m


def predict(m, X, k):
    # Preserve a differentiable path from the final pass to initial image features.
    src = m.initialize_latent_state(X)
    lat = None
    with torch.no_grad():
        for _ in range(k - 1):
            out, j, lat = m.refine_latent_once(X, src, lat)
            lat = lat.detach().contiguous()
            del out
    out, j, _ = m.refine_latent_once(X, src, lat)
    return m.decode_refinement(X, out, j)


def metric(m, b, k):
    X, z, t = b
    p, d = predict(m, X, k)
    valid = (z > 0.25) & (z < 6)
    if not valid.any():
        raise ValueError("empty depth mask")
    scale = (z[valid] / d.detach()[valid].clamp_min(0.001)).median()
    D = d[valid].clamp_min(0.001) * scale
    dep = F.smooth_l1_loss(D.log(), z[valid].log(), beta=0.12)
    R = quat_to_mat(p[..., 3:7])
    R = R @ R[:, :1].mT
    tr = (p[..., :3] - (R @ p[:, :1, :3, None]).squeeze(-1)) * scale
    G = t[..., :3, :3]
    rot = F.smooth_l1_loss(R, G, beta=0.05)
    trans = F.smooth_l1_loss(tr, t[..., :3, 3], beta=0.08)
    fov = p.new_tensor([2 * math.atan(144 / 340), 2 * math.atan(192 / 340)])
    L = dep + rot + 0.75 * trans + 0.4 * (p[..., 7:] - fov).square().mean()
    with torch.no_grad():
        angle = torch.rad2deg(
            torch.acos(((R * G).sum((-1, -2)) * 0.5 - 0.5).clamp(-1, 1))
        )
        vals = torch.stack(
            [
                L.detach(),
                (D - z[valid]).abs().mean(),
                angle[:, 1:].mean(),
                (tr - t[..., :3, 3])[:, 1:].norm(dim=-1).mean(),
            ]
        )
    return L, vals


def optimizer(m):
    groups = {}
    for name, p in m.named_parameters():
        if not p.requires_grad:
            continue
        lr = (
            1e-5
            if name.startswith("token_fusion.")
            else (5e-7 if name.startswith("image_encoder.") else 1e-6)
        )
        if name.endswith((".A", ".B")):
            lr = 5e-5
        groups.setdefault((lr, 0.05 if p.ndim >= 2 else 0.0), []).append(p)
    return torch.optim.AdamW(
        [dict(params=v, lr=l, weight_decay=w) for (l, w), v in groups.items()],
        foreach=False,
        betas=(0.9, 0.95),
    )


def audit(m):
    missing = [
        name
        for name, p in m.named_parameters()
        if p.requires_grad and p.grad is None
    ]
    print("Missing gradients:", missing, flush=True)
    if missing:
        raise RuntimeError("Disconnected parameters")
    for name in [
        "image_encoder",
        "aggregator",
        "token_fusion",
        "camera_head",
        "dense_head",
    ]:
        if not any(p.requires_grad for p in getattr(m, name).parameters()):
            continue
        norm = (
            torch.stack(
                [
                    p.grad.norm()
                    for p in getattr(m, name).parameters()
                    if p.requires_grad
                ]
            )
            .norm()
            .item()
        )
        print(name, "gradient norm", norm, flush=True)
        if not (math.isfinite(norm) and norm > 0):
            raise RuntimeError(name)


if __name__ == "__main__" and os.environ.get("CHECK_CPU") == "1":
    torch.set_num_threads(6)
    m = build("cpu").train()
    print(
        "trainable",
        sum(p.numel() for p in m.parameters() if p.requires_grad),
        flush=True,
    )
    opt = optimizer(m)
    b = window(load("1_desk"), np.random.default_rng(0), 2, "cpu", 128)
    L, v = metric(m, b, 2)
    print("metrics", v, flush=True)
    L.backward()
    audit(m)
    print(
        "norm",
        torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1.0, error_if_nonfinite=True
        ),
    )
    w = m.token_fusion.weight.detach().clone()
    opt.step()
    assert not torch.equal(m.token_fusion.weight, w)
    print("CPU AdamW OK")
    raise SystemExit

METRICS = [
    "loss",
    "depth_mae_m_aligned",
    "rotation_deg",
    "translation_m_aligned",
]


@torch.no_grad()
def evaluate(m, seq, args, writer, step, label):
    m.eval()
    rng = np.random.default_rng(807)
    vals = {k: [] for k in [1, 2, 4]}
    for _ in range(args.windows):
        b = window(seq, rng, args.views, args.device, args.width)
        for k in vals:
            vals[k].append(metric(m, b, k)[1])
    for k in vals:
        vals[k] = torch.stack(vals[k]).mean(0).tolist()
        if not np.isfinite(vals[k]).all():
            raise FloatingPointError("validation")
        print(label, step, "K", k, dict(zip(METRICS, vals[k])), flush=True)
        for key, y in zip(METRICS, vals[k]):
            writer.add_scalar(f"{label}/K{k}/{key}", y, step)
    m.train()
    return vals[4][0]


def main():
    from torch.utils.tensorboard import SummaryWriter

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "lora"], default="full")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--layers", type=int, default=4)
    for key, v in dict(
        steps=500, views=4, width=384, accum=2, interval=100, windows=4, until=0
    ).items():
        ap.add_argument("--" + key, type=int, default=v)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--out", type=Path, default=Path("results/full"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    if (
        args.width not in (128, 192, 256, 320, 384)
        or not 2 <= args.views <= 32
        or min(args.accum, args.windows, args.interval, args.steps) < 1
    ):
        ap.error("invalid shape or schedule")
    cuda = args.device == "cuda"
    if cuda:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Use an Ampere or newer GPU with BF16")
        print(torch.cuda.get_device_name(), torch.__version__)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    config = {
        k: v
        for k, v in vars(args).items()
        if k not in ("out", "until", "resume", "test")
    }
    if args.resume or args.test:
        if config != json.loads((out / "config.json").read_text()):
            ap.error("use the original settings")
    else:
        with (out / "config.json").open("x") as f:
            json.dump(config, f)
    torch.manual_seed(47)
    m = build(args.device).train()
    if args.mode == "lora":
        if args.rank < 1:
            ap.error("rank must be positive")
        adapter.attach(m, args.rank, args.layers)
    print(
        "trainable",
        sum(p.numel() for p in m.parameters() if p.requires_grad),
        config,
    )
    writer = SummaryWriter(str(out / "tb"), flush_secs=5)
    if args.test:
        adapter.restore(m, load_file(out / "best.safetensors"))
        evaluate(m, load(TEST[0]), args, writer, 0, "test")
        writer.close()
        return
    opt = optimizer(m)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda i: (
            min(1.0, (i + 1) / min(20, max(1, args.steps // 10)))
            * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * i / args.steps)))
        ),
    )
    train = [load(s) for s in TRAIN]
    val = load(VAL[0])
    start = 0
    best = float("inf")

    def validate(i):
        nonlocal best
        score = evaluate(m, val, args, writer, i, "validation")
        if score < best:
            best = score
            save_file(
                adapter.state(m),
                out / "pending.safetensors",
                metadata={"step": str(i), "val_k4_loss": str(best)},
            )
            (out / "pending.safetensors").replace(out / "best.safetensors")

    if args.resume:
        state = torch.load(
            last, map_location="cpu", weights_only=True, mmap=True
        )
        adapter.restore(m, state["model"])
        opt.load_state_dict(state["opt"])
        schedule.load_state_dict(state["schedule"])
        start, best = state["step"], state["best"]
        torch.set_rng_state(state["rng"])
        if cuda:
            torch.cuda.set_rng_state(state["cuda"])
        del state
        print("Resumed", start)
    elif not args.probe:
        validate(0)
    i = start
    for i in range(start + 1, args.steps + 1):
        begin = time.monotonic()
        opt.zero_grad(set_to_none=True)
        rng = np.random.default_rng(47000 + i)
        metrics = []
        for j in range(args.accum):
            s = int(rng.integers(len(train)))
            n = (
                int(rng.integers(2, args.views + 1))
                if not args.probe
                else args.views
            )
            k = (
                4
                if args.probe or (i == 1 and j == 0)
                else int(rng.integers(2, 5))
            )
            b = window(train[s], rng, n, args.device, args.width)
            L, v = metric(m, b, k)
            (L / args.accum).backward()
            metrics.append(v)
        if i == start + 1:
            audit(m)
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1.0, error_if_nonfinite=True
        )
        lr = opt.param_groups[0]["lr"]
        opt.step()
        schedule.step()
        vals = torch.stack(metrics).mean(0).tolist()
        peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0
        print(
            f"{i}/{args.steps} {TRAIN[s]} last_views={n} K={k} loss={vals[0]:.5f} lr0={lr:.3g} peak={peak:.2f}GiB step={time.monotonic() - begin:.2f}s",
            flush=True,
        )
        for key, y in zip(
            METRICS + ["grad", "peak_GiB", "lr0"],
            vals + [float(norm), peak, lr],
        ):
            writer.add_scalar("train/" + key, y, i)
        if args.probe:
            continue
        if i % args.interval == 0 or i in (args.steps, args.until):
            validate(i)
            torch.save(
                dict(
                    step=i,
                    best=best,
                    model=adapter.state(m),
                    opt=opt.state_dict(),
                    schedule=schedule.state_dict(),
                    rng=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state() if cuda else None,
                ),
                out / "last.tmp",
            )
            (out / "last.tmp").replace(last)
            writer.flush()
            if i == args.until:
                break
    if not args.probe and i == args.steps:
        save_file(adapter.state(m), out / "final.safetensors")
    writer.close()
    print("Finished", out)


if __name__ == "__main__":
    main()
