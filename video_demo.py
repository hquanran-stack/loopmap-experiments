"""Local Gradio video reconstruction using the pinned LoopMap demo."""

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.parse import quote

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import cv2
import gradio as gr
import numpy as np
import torch

from floor_alignment import level_scene

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results/gradio"
THREE = ROOT / "work/viewer/node_modules/three"
UPSTREAM = ROOT / "third_party/loopmap"
if not (UPSTREAM / "demo/demo_gradio.py").is_file():
    raise SystemExit("请先按 README 下载 LoopMap 源码到 third_party/loopmap")
sys.path.insert(0, str(UPSTREAM))
from demo import demo_gradio as demo


def reconstruct(video, frames, steps):
    """Use the official Gradio SLAM callback for CLI and web uploads alike."""
    if not video or not Path(video).is_file():
        raise gr.Error("请先选择视频")
    run, _, _ = demo.handle_uploads(None, str(video), 0, demo.SLAM_MODE)
    print(f"{Path(video).name} -> {run}", flush=True)
    if demo.ARGS.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    result = demo.reconstruct_slam(
        run,
        max_steps=steps,
        decode_text="",
        cutoff=demo.LATENT_TOKEN_RMSE_DEFAULT_CUTOFF,
        patience=1,
        stream_fps=0,
        token_budget=0,
        max_keyframes=frames,
        keyframe_hz=0,
        min_keyframe_hz=0,
        memory_efficient=True,
        show_cameras=True,
        mask_sky=False,
        filter_black=False,
        filter_white=False,
        filter_edges=True,
    )
    print(result[3], flush=True)
    level_scene(Path(result[2]))
    if demo.ARGS.device == "cuda":
        print(
            f"Peak allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
            flush=True,
        )
    # Only completed runs appear in history.
    (Path(run) / "source.json").write_text(
        json.dumps(Path(video).name, ensure_ascii=False), encoding="utf-8"
    )
    return Path(run).name


def history():
    choices = {}
    for source in sorted(OUTPUT.glob("run_*/source.json"), reverse=True):
        run = source.parent
        folder = run / "slam"
        if not all((folder / f).is_file() for f in ("summary.json", "K_stop.npz")):
            continue
        if not any(folder.glob("scene_*.glb")):
            continue
        name = Path(json.loads(source.read_text(encoding="utf-8"))).stem
        if len(name) > 14:
            name = f"{name[:8]}…{name[-4:]}"
        count = json.loads((folder / "summary.json").read_text())["num_keyframes"]
        stamp = run.name[13:19]
        choices[run.name] = (
            f"{name} · {count} 帧 · {stamp[:2]}:{stamp[2:4]}:{stamp[4:]}"
        )
    return choices


def previews(path):
    """Sample RGB/depth pairs on one shared colour scale per reconstruction."""
    with np.load(path, allow_pickle=False) as data:
        frames = data["keyframes"]
        indices = np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int)
        rgb = (data["images"][indices].transpose(0, 2, 3, 1) * 255).astype(np.uint8)
        depths = data["depth"][indices]
    valid = np.isfinite(depths) & (depths > 0)
    if not valid.any():
        raise gr.Error("重建没有有效深度，请使用重叠更多的视频重试")
    lo, hi = np.percentile(depths[valid], [2, 98])
    scale = np.where(valid, (hi - depths) / max(hi - lo, 1e-6), 0)
    gray = (np.clip(scale, 0, 1) * 255).astype(np.uint8)
    pairs = []
    for i, index in enumerate(indices):
        colors = cv2.applyColorMap(gray[i], cv2.COLORMAP_MAGMA)[:, :, ::-1]
        colors[~valid[i]] = 0
        pairs.append((np.vstack((rgb[i], colors)), f"帧 {frames[index]}"))
    return pairs


def show(run_id):
    if run_id not in history():
        raise gr.Error("请选择已完成的重建")
    folder = OUTPUT / run_id / "slam"
    info = json.loads((folder / "summary.json").read_text())
    original = next(folder.glob("scene_*.glb"))
    glb = level_scene(original)
    step = info["stop_step"]
    viewer = demo.viewer_html([(step, f"K = {step}", glb)], 0)
    h, w = info["resolution_hw"]
    stats = (
        f"**{info['num_keyframes']}** 个关键帧 / {info['num_frames']} 帧　"
        f"**{w} × {h}**　迭代 **{step}** 次　推理 **{info['seconds']:.1f}** 秒"
    )
    files = {}
    if glb != original:
        stats += "　**地面已调平**"
        files["调平场景 GLB"] = glb
    else:
        stats += "　未检测到可靠地面，显示原始场景"
    files.update(
        {
            "原始场景 GLB": original,
            "原始关键帧 NPZ": folder / "K_stop.npz",
            "原始轨迹 NPZ": folder / "trajectory.npz",
            "原始轨迹 TUM": folder / "trajectory_tum.txt",
        }
    )
    links = "　 · 　".join(
        f'<a download href="/gradio_api/file={quote(str(path))}">{label}</a>'
        for label, path in files.items()
    )
    return viewer, stats, links, previews(folder / "K_stop.npz")


def selector(selected=None):
    runs = history()
    return gr.Dropdown(
        choices=[(label, key) for key, label in runs.items()],
        value=selected or next(iter(runs), None),
        label="本地重建记录",
        interactive=True,
    )


def submit(video, frames, steps):
    key = reconstruct(video, frames, steps)
    return selector(key), *show(key)


def build_app():
    with gr.Blocks(title="LoopMap · 视频重建") as app:
        gr.Markdown("# LoopMap · 视频重建")
        with gr.Row():
            with gr.Column(scale=1, min_width=280):
                runs = selector()
                video = gr.File(label="新视频", file_types=["video"], type="filepath")
                frames = gr.Slider(4, 80, value=60, step=1, label="关键帧上限")
                steps = gr.Slider(1, 32, value=16, step=1, label="最大迭代次数")
                button = gr.Button("开始重建", variant="primary")
                gr.Markdown(
                    "只在本机处理。显存不足时请减少关键帧。非关键帧的位姿由插值得到，场景尺度是相对的。"
                )
            with gr.Column(scale=3):
                stats = gr.Markdown()
                viewer = gr.HTML(elem_id="loopmap-viewer")
                links = gr.HTML()
                gr.Markdown(
                    "拖动旋转，滚轮缩放。点击 **Overview** 查看全景，调大 **Camera size** 查看相机与轨迹。"
                )
        gr.Markdown("### 关键帧与预测深度\n上图为输入，下图由近到远从亮黄过渡到暗紫。")
        gallery = gr.Gallery(
            show_label=False,
            columns=6,
            rows=1,
            height=225,
            object_fit="contain",
            interactive=False,
        )
        outputs = [viewer, stats, links, gallery]
        if history():
            app.load(show, runs, outputs)
        runs.input(show, runs, outputs)
        button.click(
            submit, [video, frames, steps], [runs, *outputs], concurrency_limit=1
        )
    return app


def serve(port):
    import uvicorn
    from fastapi import FastAPI
    from fastapi.staticfiles import StaticFiles

    server = FastAPI()
    # The pinned viewer scales the frustums, but leaves the path across the
    # first camera. Keep both overlays behind the same slider.
    demo.VIEWER_TEMPLATE = (
        demo.VIEWER_TEMPLATE.replace('stored("pointSize", 2)', 'stored("pointSize", 4)')
        # Keep the horizon level even when the source camera was rolled.
        .replace("camera.up.copy(up);", "camera.up.set(0, 1, 0);")
        .replace('stored("cameraSize", 1)', 'stored("cameraSize", 0)')
        .replace(
            "for (const c of pass.cameras)",
            'const path = pass.group?.getObjectByName("trajectory");\n'
            "    if (path) path.visible = cameraSize > 0;\n"
            "    for (const c of pass.cameras)",
        )
    )
    if (THREE / "build/three.module.js").is_file():
        server.mount("/three", StaticFiles(directory=THREE))
        demo.VIEWER_TEMPLATE = demo.VIEWER_TEMPLATE.replace(
            "https://cdn.jsdelivr.net/npm/three@0.170.0/", "/three/"
        )
    gr.mount_gradio_app(
        server,
        build_app().queue(max_size=4),
        path="/",
        css=demo.DEMO_CSS,
        footer_links=[],
        server_name="127.0.0.1",
        server_port=port,
        allowed_paths=[str(OUTPUT)],
    )
    uvicorn.run(server, host="127.0.0.1", port=port, access_log=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--long-side", type=int, default=320)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--batch-only", action="store_true")
    parser.add_argument("videos", nargs="*", type=Path)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error("找不到权重文件")
    if args.long_side <= 0 or args.long_side % 16 or args.frames < 2 or args.steps < 1:
        parser.error("长边须为 16 的正整数倍，至少 2 个关键帧和 1 次迭代")
    if args.batch_only and not args.videos:
        parser.error("--batch-only 需要视频路径")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    demo.ARGS = argparse.Namespace(
        checkpoint=str(args.checkpoint),
        device="cuda" if torch.cuda.is_available() else "cpu",
        workdir=str(OUTPUT),
        long_side=args.long_side,
        keep_states=0,
        max_points=1_500_000,
    )
    for video in args.videos:
        reconstruct(video, args.frames, args.steps)
    if not args.batch_only:
        serve(args.port)


if __name__ == "__main__":
    main()
