import json
import sys
from pathlib import Path
import numpy as np
import torch
from train import TRAIN, VAL, TEST, load, window, build, metric


def check():
    rows = []
    for split, names in [("train", TRAIN), ("validation", VAL), ("test", TEST)]:
        for name in names:
            x, z, C, t = load(name)
            n = len(t)
            assert x.shape == (n, 288, 384, 3) and z.shape == (n, 288, 384)
            assert z.dtype == np.uint16 and x.dtype == np.uint8
            assert np.isfinite(C).all() and np.allclose(
                np.linalg.det(C[:, :3, :3]), 1, atol=1e-5
            )
            assert (
                np.all(np.diff(t[:, 0]) > 0)
                and len(np.unique(t[:, 1])) == n
                and np.max(abs(t[:, 0] - t[:, 1])) < 0.020
            )
            assert ((z > 0).mean((1, 2)) > 0.3).all()
            rows.append(
                dict(
                    split=split,
                    sequence=name,
                    frames=n,
                    max_offset_ms=float(np.max(abs(t[:, 0] - t[:, 1])) * 1000),
                    url=f"https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg{name[0]}/rgbd_dataset_freiburg{name}.tgz",
                )
            )
        print(
            split, sum(row["frames"] for row in rows if row["split"] == split)
        )
    assert len({row["sequence"] for row in rows}) == len(rows)
    if "--write" in sys.argv:
        Path("manifest.json").write_text(json.dumps(rows, indent=2))
    else:
        assert rows == json.loads(Path("manifest.json").read_text())
    print("Data OK")


if __name__ == "__main__":
    check()
    if "--gpu" in sys.argv:
        assert torch.cuda.is_bf16_supported()
        print(torch.__version__, torch.cuda.get_device_name())
        with torch.no_grad():
            model = build("cuda").eval()
            b = window(load(VAL[0]), np.random.default_rng(33), 2, "cuda", 192)
            scores = metric(model, b, 2)[1]
            assert torch.isfinite(scores).all()
            print("GPU forward OK", scores)
