import time, sys, cv2, numpy as np, tarfile, io, json
from pathlib import Path
from scipy.spatial.transform import Rotation, Slerp
from scipy.interpolate import interp1d

cv2.setNumThreads(1)
# Reproject registered RGB-D to the same 384 x 288 ideal camera
K = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1.0]])
D = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])
M = np.array([[340.0, 0, 192], [0, 340.0, 144], [0, 0, 1.0]])
maps = cv2.initUndistortRectifyMap(K, D, None, M, (384, 288), cv2.CV_32FC1)


def prepare(path):
    s = path.stem
    rgb = {}
    dep = {}
    gt = None
    if s.startswith("3_"):
        k3 = np.array([[535.4, 0, 320.1], [0, 539.2, 247.6], [0, 0, 1.0]])
        mapping = cv2.initUndistortRectifyMap(
            k3, np.zeros(5), None, M, (384, 288), cv2.CV_32FC1
        )
    else:
        mapping = maps
    with tarfile.open(path, "r|gz") as ar:
        for a in ar:
            f = Path(a.name)
            if not a.isfile():
                continue
            if f.name == "groundtruth.txt":
                gt = np.loadtxt(io.BytesIO(ar.extractfile(a).read()))
            if f.suffix != ".png" or f.parent.name not in ["rgb", "depth"]:
                continue
            im = cv2.imdecode(
                np.frombuffer(ar.extractfile(a).read(), np.uint8), -1
            )
            ts = float(f.stem)
            if f.parent.name == "depth":
                assert im.dtype == np.uint16
                dep[ts] = cv2.remap(im, *mapping, cv2.INTER_NEAREST)
            else:
                # prefilter before sampling
                rgb[ts] = cv2.remap(
                    cv2.GaussianBlur(im, (5, 5), 0.7),
                    *mapping,
                    cv2.INTER_LINEAR,
                )[:, :, ::-1]
    assert gt is not None and len(gt) > 100
    gt = gt[np.r_[True, np.diff(gt[:, 0]) > 0]]
    t = gt[:, 0]
    dr = np.array(sorted(dep))
    rs = np.array(sorted(rgb))
    candidates = []
    for u in rs:
        k = np.searchsorted(t, u)
        if k == 0 or k >= len(t) or t[k] - t[k - 1] > 0.05:
            continue
        v = dr[np.argmin(abs(u - dr))]
        if abs(u - v) < 0.020 and (dep[v] > 0).mean() > 0.3:
            candidates.append((abs(u - v), u, v))
    assigned = {}
    for _, u, v in sorted(candidates):
        assigned.setdefault(v, u)
    uv = sorted((u, v) for v, u in assigned.items())
    x = np.stack([rgb[u] for u, v in uv])
    z = np.stack([dep[v] for u, v in uv])
    stamps = np.array(uv)
    rt = stamps[:, 0]
    C = np.tile(np.eye(4), (len(x), 1, 1))
    C[:, :3, :3] = Slerp(t, Rotation.from_quat(gt[:, 4:]))(rt).as_matrix()
    C[:, :3, 3] = interp1d(t, gt[:, 1:4], axis=0)(rt)
    info = dict(
        rgb=len(rgb),
        depth=len(dep),
        gt=len(gt),
        paired=len(x),
        dt_median_ms=float(np.median(abs(rt - stamps[:, 1])) * 1000),
        dt_max_ms=float(np.max(abs(rt - stamps[:, 1])) * 1000),
        valid_pct=float((z > 0).mean() * 100),
    )
    print(s, info, flush=True)
    assert len(x) > 100

    folder = Path("data") / s
    folder.mkdir(exist_ok=True, parents=True)
    for key, v in dict(x=x, z=z, C=C.astype("f"), times=stamps).items():
        np.save(folder / (key + ".npy"), v)
    (folder / "info.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    from multiprocessing import Pool

    root = Path(sys.argv[1])
    paths = list(root.glob("*.tgz")) + list((root / "more").glob("*.tgz"))
    assert len(paths) == 9
    with Pool(3) as pool:
        pool.map(prepare, paths)
