# LoopMap 视频三维重建与 LoRA 微调实验

本项目基于 [LoopMap](https://github.com/facebookresearch/loopmap/tree/c9000a8307def5920f118fdb3dc70438f164d3f6) 实现本地视频三维重建，新增**自动地面调平**，校正首帧相机倾斜造成的场景歪斜。通过中文 Gradio 界面可以查看彩色点云、预测深度和相机轨迹，下载三维场景。仓库也提供基于 TUM RGB-D 的 LoRA 微调与评估脚本。

## 本项目的优化 · 自动地面调平

LoopMap 的[推理解码函数](https://github.com/facebookresearch/loopmap/blob/c9000a8307def5920f118fdb3dc70438f164d3f6/loopmap/inference.py#L197-L240)默认启用 `relative_to_first_view=True`。模型先预测相机位姿，解码时用 `inv(T₀) @ Tᵢ` 将各帧位姿和点云统一到第一帧相机坐标系。视频模式的[关键帧采样](https://github.com/facebookresearch/loopmap/blob/c9000a8307def5920f118fdb3dc70438f164d3f6/loopmap/slam.py#L53-L61)包含视频首帧。拍摄开始时，如果手机向下俯拍或向一侧倾斜，重建出的地面在三维查看器中也会跟着倾斜。旋转查看视角只能暂时改变画面，导出的场景依然会歪。

本项目在推理后加入了几何校正，已有结果也可以直接使用，无需重新跑模型。

1. 利用多个关键帧的相机朝向估计上方，再根据深度点云的局部法向筛选朝上的表面。
2. 从相机下方较低的区域拟合地面，逐步剔除偏离平面的点，降低桌面、墙面和噪点的干扰。
3. 对点云、相机和运动轨迹应用同一个刚体变换，将地面放到 glTF 的 Y = 0 平面，并让查看器以世界竖直方向为准。场景内的相对距离和相机之间的相对位姿保持不变。

| 室内视频实测 | 关键帧 | 校正前估计倾角 | 导出后拟合残余倾角 |
|---|---:|---:|---:|
| 视频一 | 59 | 20.22° | 0.034° |
| 视频二 | 60 | 32.97° | 0.029° |
| 视频二 | 78 | 32.94° | 0.015° |

以上结果使用官方权重。复核时重新读取调平后的 GLB，取高度绝对值小于 0.04 个场景单位的点拟合平面，计算其法向与竖直轴的夹角。该指标只反映导出点云的水平程度，无法验证真实重力方向、绝对尺度或 LoRA 训练收益。

**适用范围**　适合能看到较大平坦地面的室内视频。缺少地面、存在斜坡或多层地面时，算法可能选错平面。多帧支持不足时保留原始场景。调平不会修复重建中的缺失、重影或局部变形。

## 用官方权重重建视频

`video_demo.py` 在本地提供中文 Gradio 界面，调用上游 Gradio 演示的关键帧 SLAM 和三维查看器。此入口独立于下方的 LoRA 训练流程，无需 TUM、私人离线包或 `setup.sh`。请从 [facebook/loopmap](https://huggingface.co/facebook/loopmap) 获取官方 `model.safetensors`，遵守模型许可。官方模型的重建结果不能用于证明 LoRA 微调效果。

在仓库根目录执行以下命令。示例使用 Python 3.12 和 CUDA 12.8，其他平台请按本机环境选择 PyTorch。演示依赖上游仓库中的 `demo/` 和 `assets/`，请保留指定版本的源码目录。

```bash
git clone --no-checkout https://github.com/facebookresearch/loopmap.git third_party/loopmap
git -C third_party/loopmap checkout --detach c9000a8307def5920f118fdb3dc70438f164d3f6
python3.12 -m venv work/demo-env
source work/demo-env/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e 'third_party/loopmap[demo]' 'gradio>=6,<7'
# 可选。安装后浏览器从本机加载 Three.js，否则使用官方查看器的 jsDelivr 地址。
npm install --prefix work/viewer --ignore-scripts three@0.170.0
```

把下方路径替换为实际权重位置。已有环境时只需运行第一条命令，打开 <http://127.0.0.1:7860>。上传一段视频并点击“开始重建”，或用“本地重建记录”切换已有场景。

```bash
work/demo-env/bin/python video_demo.py --checkpoint /path/to/model.safetensors
# 也可按顺序处理多个文件，完成后退出。去掉 --batch-only 可在完成后启动网页。
work/demo-env/bin/python video_demo.py --checkpoint /path/to/model.safetensors \
    --batch-only --frames 60 --steps 16 --long-side 320 first.mp4 second.mp4
```

每个视频会在 `results/gradio/run_*/` 下单独保存输入副本和结果。子目录 `slam/` 包含彩色点云与相机轨迹场景（GLB）、关键帧深度和位姿（`K_stop.npz`）、全帧轨迹（NPZ 和 TUM）及 `summary.json`。这些目录由 Git 忽略。网页仅监听本机，停止服务后结果仍保留。

打开历史记录时，网页会自动为旧场景生成调平副本。看到“地面已调平”后，可下载 **调平场景 GLB**（`leveled_scene_*.glb`）。原始 GLB、关键帧 NPZ、轨迹 NPZ 和 TUM 保留原坐标，不能直接叠加到调平场景。

点击 **Overview** 查看整体布局，调大 **Camera size** 显示相机和轨迹。下方的关键帧预览使用相同色标显示本次重建的采样深度，近处亮、远处暗。不同视频的颜色不能直接比较距离。

本机使用 RTX 5060 8 GB、PyTorch 2.9.1+cu128 和 Gradio 6.34.0 测试，两段室内视频在 320 × 176 分辨率下分别用 59 和 60 个关键帧完成重建。较长视频将上限调至 80 后选中 78 帧，PyTorch 分配显存峰值为 6.06 GiB。上限为 96 时遇到 CUDA 解码错误，网页默认上限为 60。这些记录仅验证推理流程，未与真值比较。

关键帧均匀覆盖首尾，实际数量可能小于上限。模型只重建关键帧，其他帧的相机位姿由插值得到。场景使用相对尺度。快速转动、近距离遮挡和缺少纹理的区域可能产生重影或错位。显存不足时先降低关键帧上限，必要时用较小的 `--long-side`（16 的正整数倍）重启。

## 脚本说明

| 文件 | 作用 |
|---|---|
| `video_demo.py`、`floor_alignment.py` | Gradio 视频重建、地面拟合与 GLB 导出 |
| `prepare.py`、`manifest.json`、`verify.py` | 处理数据、记录序列来源、检查时间和矩阵 |
| `adapter.py`、`train.py` | LoRA 模块、训练和验证 |
| `lora.sh`、`cloud16.sh`、`run.sh` | 8 视图、16 视图与全参数实验入口 |
| `export_lora.py` | 将适配器合并到指定基础权重 |

## LoRA 微调实验

使用 TUM RGB-D 序列微调 LoopMap。训练从 VGGT-Ω 迁移并经过融合层适配的权重开始，冻结主干参数，更新注意力层的 LoRA 参数和特征融合层。

**验证进度**　已在 RTX 4060 Laptop GPU 上完成 4 视图、2 步训练和权重合并测试，并用 8 视图跑通单步更新。完整训练后的重建质量仍待评估。

<details>
<summary>展开查看离线训练包的使用说明和实验配置</summary>

## 如何恢复实验环境

已有完整离线包时，先在独立目录解包，再对照脚本版本。仅克隆本仓库无法直接运行 `setup.sh`。该脚本需要离线包中的 `SHA256SUMS`、`wheels/`、`data/`、`loopmap/` 和 `weights/start.safetensors`。请从自己的备份恢复，保留原许可。相关上游为 [LoopMap 指定版本](https://github.com/facebookresearch/loopmap/tree/c9000a8307def5920f118fdb3dc70438f164d3f6)。许可文本见 `LOOPMAP-LICENSE` 与 `VGGT-LICENSE.txt`。

下面的操作针对原来的私人离线包。


## 第一次使用

选 Linux x86_64、Python 3.12、预装 GPU 版 PyTorch 的镜像。本地验证环境为 Ubuntu 22.04、PyTorch 2.9.1+cu128。建议单张 RTX 4090 24GB，CPU 内存 32GB，数据盘空余至少 35 GiB。归档约 8.5 GiB，解包后另占相近空间。使用全参数入口时建议 80GB GPU 和 70 GiB 空闲盘。实际用量以 probe 为准。

将 LoopMap-AutoDL.tar 上传到本人私有实例数据盘。假设目录为 /root/autodl-tmp，第一次在空目录执行以下命令。二次连接跳过解包。包内含代码、权重、处理后的 TUM 数据和 30 个 Python 依赖 wheel，依赖镜像提供 Python、pip、PyTorch 及其 CUDA 环境。

```bash
cd /root/autodl-tmp
tar -xf LoopMap-AutoDL.tar
cd LoopMap-AutoDL
bash setup.sh
bash lora.sh probe
```

setup 校验文件哈希，把额外依赖离线装进 .deps，检查全部数据并执行 GPU 前向。probe 只做 3 次更新，不保存模型，记录最大视图数配置的速度和显存。每次 probe 都从同一初始权重开始。确认显存与预算，再在 VS Code Remote-SSH 的终端执行下一步。关闭终端可能中断训练，可在已安装 tmux 的实例上先执行 tmux new -s loopmap。

```bash
bash lora.sh train
```

先在第 20 步暂停。检查 results/terminal.log 中的耗时、显存、loss 和 validation。下方命令会按同一个 500 步计划继续。断线后同样用 resume，从最近完整的 last.pt 恢复，尚未保存的步数需重跑。首次 20 步内中断且没有 last.pt 时，将未完成目录改名后重新 train。默认每 100 步保存一次，另在 20 和最后一步保存。

```bash
bash lora.sh resume
```

在第二个终端运行 bash lora.sh tb，通过 VS Code 转发 6006 端口。也可在 VS Code 打开远程解包目录，选择“终端 → 运行任务”，使用预置的 8 视图 LoRA 任务。测试只在选定方案后运行一次。

```bash
bash lora.sh test
```

16 视图实验将上述 lora.sh 全部替换为 cloud16.sh，单独写入 results/lora16。先 probe 再决定是否启动。全参数对照用 run.sh，独立写入 results/full，默认最多 4 帧。不要同时启动多个训练。脚本退出后云机可能继续计费，下载并检查结果后在平台关机。

## 拿回结果

下载 results/lora 整个目录及 results/terminal.log。best.safetensors 和 final.safetensors 仅含融合层与 LoRA 参数，需保留本包 weights/start.safetensors。best 的选择包括第 0 步，指标未改善时会保留初始模型。用下方命令在本机项目目录或云端合并，生成可供 LoopMap 加载的完整权重。16 视图请替换路径。

```bash
PYTHONPATH="$PWD/.deps" python export_lora.py results/lora --which best
```

## Linux 微调实验的范围

- 离线训练包的起点为 VGGT-Ω 416 迁移至 LoopMap 后经 160 步融合层训练的模型。源码来自 facebookresearch/loopmap 的 c9000a8307def5920f118fdb3dc70438f164d3f6。非官方 LoopMap 权重。遵守随包 LICENSE、VGGT-LICENSE.txt，限非商业科研使用。仅限私人实例，勿公开分发。
- 训练使用 7 条 TUM RGB-D 序列，验证 1_xyz，测试 1_desk2。清单及原始来源见 manifest.json。序列级分离，同一环境的视角可能相似。历史实验已使用部分序列，结果仅作内部对照。原始 tgz 不随包上传。本地重建数据可在空工作副本运行 python prepare.py 原始目录，需保持原有文件名和 more 子目录。执行 python verify.py --write 更新清单，重做哈希。
- 原图去畸变、RGB 与深度时间差小于 20 ms，真值位姿插值，384×288，焦距 340 px，深度单位换算除以 5000。每个窗口用一组尺度对齐深度与相对平移。报告的对齐误差不能解释为无尺度校正的公制定位精度。
- 每次随机采样 2 至 8 视图，K 取 2、3 或 4，前几轮隐状态停止梯度，仅最后一轮反向。训练采用 AdamW、梯度检查点、BF16 编码与聚合、FP32 几何解码，累积两次梯度，裁剪范数 1。验证用固定 4 个窗口对比 K=1、2、4，按 K=4 综合验证损失选权重。该实验未复刻论文内部数据、优化器组合及分布式规模。
- LoRA 插入最后四对帧内与跨帧注意力的 QKV 及输出投影，rank 8，alpha 16，峰值学习率 5e-5，融合层 1e-5。主干原始参数和预测头冻结。全参数对照的图像编码器 5e-7，融合层 1e-5，其余 1e-6。两种模式都使用预热和余弦衰减。
- 训练脚本仅写本地日志，不会自动创建实例或关闭云机。自定义训练参数时，train、resume 和 test 需一致。只加载自己保存的断点。

</details>
