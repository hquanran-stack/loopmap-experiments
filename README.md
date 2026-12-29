# LoopMap 视频三维重建与自动地面调平

用手机拍一段室内视频，在本地浏览器里查看彩色点云、相机轨迹和关键帧深度，导出调平后的 GLB 场景。项目直接使用 [LoopMap 官方权重](https://huggingface.co/facebook/loopmap)，无需训练。

本项目在官方推理流程上增加了**自动地面调平**和中文 Gradio 界面。即使拍摄开始时手机向下倾斜，也能利用后续画面中可见的地面校正整个场景。历史记录可以直接打开，无需重复推理。

![中文 Gradio 界面展示室内视频重建的彩色点云，下方为关键帧和预测深度](docs/images/gradio.png)

## 为什么需要调平

LoopMap 的[推理解码函数](https://github.com/facebookresearch/loopmap/blob/c9000a8307def5920f118fdb3dc70438f164d3f6/loopmap/inference.py#L197-L240)默认启用 `relative_to_first_view=True`，将相机位姿和点云统一到第一帧相机坐标系。[视频关键帧采样](https://github.com/facebookresearch/loopmap/blob/c9000a8307def5920f118fdb3dc70438f164d3f6/loopmap/slam.py#L53-L61)包含视频首帧。如果首帧相机有俯仰或侧倾，地面也会随之倾斜。只在查看器里旋转视角，无法改变导出文件的坐标。

下图是同一段视频、同一组 59 个关键帧的重建结果。对比窗框和柜体的竖边，可以看到调平前后的方向变化。

| 原始场景 | 自动调平后 |
|:---:|:---:|
| ![调平前的房间点云，柜体和窗框倾斜](docs/images/room-before.png) | ![调平后的房间点云，柜体和窗框恢复直立](docs/images/room-leveled.png) |

[调平模块](floor_alignment.py)先结合多帧相机朝向和点云局部法向估计竖直方向，再从相机下方较低的区域拟合地面，逐步剔除偏离平面的点。最后对点云、相机和轨迹施加同一个刚体变换，把地面放到 glTF 的 Y = 0 平面，保持相对距离和相机间的相对位姿。

### 两段室内视频的实测结果

| 视频 | 关键帧 | 校正前估计倾角 | 导出后拟合残余倾角 |
|---|---:|---:|---:|
| 视频一 | 59 | 20.22° | 0.034° |
| 视频二 | 60 | 32.97° | 0.029° |
| 视频二 | 78 | 32.94° | 0.015° |

复核时重新读取导出的 GLB，取高度绝对值小于 0.04 个场景单位的点拟合平面，再计算平面法向与竖直轴的夹角。这个数值衡量点云内部的水平程度，未使用真实重力数据或测量基准。场景采用相对尺度。

调平适合能看到较大平坦地面的室内视频。地面被遮挡、存在斜坡或多层地面时，算法可能选错平面。多帧支持不足时，网页保留原始场景。调平无法修复重建中的缺失、重影或局部变形。

## 本地运行

从 [facebook/loopmap](https://huggingface.co/facebook/loopmap) 获取官方 `model.safetensors`，遵守[模型许可](LOOPMAP-LICENSE)。以下命令从本仓库根目录执行，示例环境为 Linux、Python 3.12 和 CUDA 12.8。其他平台请安装与本机匹配的 PyTorch。

### 安装

演示会用到上游的 `demo/` 和 `assets/`，请保留指定版本的源码目录。

```bash
git clone --no-checkout https://github.com/facebookresearch/loopmap.git third_party/loopmap
git -C third_party/loopmap checkout --detach c9000a8307def5920f118fdb3dc70438f164d3f6
python3.12 -m venv work/demo-env
source work/demo-env/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

可选安装本地 Three.js，省去打开查看器时对 jsDelivr 的依赖。

```bash
npm install --prefix work/viewer --ignore-scripts three@0.170.0
```

### 启动网页

把下面的路径替换为实际权重位置。重启电脑后只需重新执行这条命令。

```bash
work/demo-env/bin/python video_demo.py --checkpoint /path/to/model.safetensors
```

打开 <http://127.0.0.1:7860>，上传视频并点击 **开始重建**，或从 **本地重建记录** 选择已有场景。点击 **Overview** 查看整体布局，调大 **Camera size** 显示相机和轨迹。下方的深度图由近到远从亮黄过渡到暗紫，每次重建单独设置色标。

### 批量处理

```bash
work/demo-env/bin/python video_demo.py --checkpoint /path/to/model.safetensors \
    --batch-only --frames 60 --steps 16 --long-side 320 first.mp4 second.mp4
```

模型只重建关键帧，其他帧的相机位姿由插值得到。关键帧均匀覆盖首尾，实际数量可能小于上限。去掉 `--batch-only` 可以在处理完成后启动网页。

本机使用 RTX 5060 8 GB、PyTorch 2.9.1+cu128 和 Gradio 6.34.0，在 320 × 176 分辨率下重建 78 个关键帧时，PyTorch 分配显存峰值为 6.06 GiB。上限为 96 时遇到 CUDA 解码错误。建议从默认的 60 帧开始，显存不足时降低关键帧上限或缩短 `--long-side`（16 的正整数倍）。

## 导出文件

每段视频的输入副本与结果保存在 `results/gradio/run_*/`，下表中的文件位于该目录的 `slam/` 子目录。网页仅监听本机，停止服务后结果仍保留。

| 文件 | 内容 |
|---|---|
| `leveled_scene_*.glb` | 调平后的彩色点云、相机和轨迹。成功拟合地面后生成 |
| `scene_*.glb` | 上游导出的原始三维场景 |
| `K_stop.npz` | 关键帧图像、深度、点云和相机参数 |
| `trajectory.npz`、`trajectory_tum.txt` | 全帧轨迹 |
| `summary.json` | 关键帧数量、迭代次数和推理耗时 |

打开旧记录时，网页会自动尝试生成调平副本。原始 NPZ 和 TUM 保留推理坐标，不能直接叠加到调平后的 GLB。

## 项目沿革

早期还没有拿到官方权重时，曾尝试从 VGGT-Ω 迁移参数并用 LoRA 微调，探索能否训练出接近 LoopMap 的模型。[旧实验记录和代码](https://github.com/hquanran-stack/loopmap-lora-experiments/tree/18f65202fe4c39ef7acdab4655d7f8c3061392a2)保留在 Git 历史中，未验证能否达到官方模型的重建质量。当前程序直接加载官方权重，以上截图和实测数据均未使用早期实验权重。
