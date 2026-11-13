# Norma Drama · ComfyUI custom nodes

两个可选节点：对齐人脸 GFPGAN 修复，以及单人动作、表情和人物遮罩预处理。
ComfyUI 原生 Wan、S2V、HuMo、InfiniteTalk 等功能不需要本插件。

**0.1.0 是源码预览版本。** CPU 回归通过不代表真实模型推理、CUDA 13.0、动作效果、
显存、时延或取消恢复已验收；这些 GPU 检查仍待完成。宿主旧版使用 MMPose，本版本
使用原生 SDPose，保留参数和输出接口，不宣称两种姿态后端效果相同。

## 安装

要求 Python 3.12+，以及包含 `SDPoseKeypointExtractor`、`SDPoseDrawKeypoints` 的 ComfyUI。
开发参考版本为 ComfyUI 0.42.1（`63be2f9b82ad0dac88a7ceaa28a9cf3154125a18`）。

在 ComfyUI 根目录执行；`python` 必须是运行 ComfyUI 的同一个解释器：

```bash
git clone --branch v0.1.0 https://github.com/norma-ai-app/norma_drama.git custom_nodes/norma_drama
python -m pip install -r custom_nodes/norma_drama/requirements.txt
```

仅启用 `segment_person=true` 时需要 SAM：

```bash
python -m pip install -r custom_nodes/norma_drama/requirements-sam.txt
```

然后重启 ComfyUI。构建 Docker 镜像时在构建阶段执行以上步骤，并固定节点 tag/commit；
不要在容器启动时更新代码或安装依赖。PyTorch 的 CUDA 版本由 ComfyUI/镜像管理，
本插件不指定 PyTorch 下载源。若启动参数禁用了所有自定义节点，需要显式允许目录名 `norma_drama`。

## 模型

通过 ComfyUI 模型目录或 `extra_model_paths.yaml` 提供模型。本插件不会下载模型。

| 功能 | 模型目录类别 | 默认文件 |
|---|---|---|
| 对齐人脸修复 | `upscale_models` | `GFPGANv1.4.pth` |
| 姿态和表情 | `checkpoints` | `sdpose_wholebody_fp16.safetensors` |
| 可选人物分割 | `sams` | `sam_vit_b_01ec64.pth` |

模型来源：[GFPGAN](https://github.com/TencentARC/GFPGAN)、
[SDPose checkpoints](https://huggingface.co/Comfy-Org/SDPose/tree/main/checkpoints)、
[Segment Anything](https://github.com/facebookresearch/segment-anything#model-checkpoints)。
模型权重遵循各自的条款，不随此仓库分发。

`pose_model`、`sam_model` 是新增可选输入；旧工作流省略它们时沿用默认文件名。
SAM 支持原版 ViT-B/L/H，文件名须以 `sam_vit_b_`、`sam_vit_l_`、`sam_vit_h_` 开头。
它不加载 SAM2/SAM3 权重。模型下拉框保留默认名称供旧工作流使用；未安装时执行会明确报错。

## 节点

### `NormaAlignedFaceRestore`

输入：`image`、`model_name`、`strength`。输出：一张 512×512 RGB 图像。

仅处理已经对齐的人脸，输入限一张、每边 32–1024 像素；不做人脸检测、自动对齐、
换脸或整图增强。GFPGAN 使用正确的有符号输入/输出范围及固定噪声，`strength=0` 返回
缩放后的原图，`strength=1` 返回修复图。可选择其他 GFPGAN 权重，执行时检查真实模型架构。

### `NormaDramaMotionPrepare`

保留原有必填参数：`images`、`segment_person`、`source_fps`、`target_fps`、`max_frames`、
`person_padding`、`mask_expand`、`mask_block`。

输出顺序保持：`pose`（身体/手）、`face`（面部）、`background`、`person_mask`。
输入限 1–241 帧、最长边 832 像素；重采样后取 `4n+1` 帧，要求输入本身为单人，
且姿态输出每帧仅有一人；本节点没有独立的多人检测器。关键点不足或无效人物遮罩会报错。
`segment_person=false` 不导入或加载 SAM，
背景为选中原帧，遮罩全零。启用分割时结合姿态选择 SAM 候选，补充头部区域并扩张、块化遮罩；
这属于人物替换的专门处理，不能视为通用高精度抠图。

模型按请求加载，使用 ComfyUI 选择的设备；SAM 和 GFPGAN 的临时模型在完成、异常或取消后
移回 CPU。帧间检查 ComfyUI 的取消标记。模型文件状态变化会使节点缓存失效，不逐次散列大文件。

## 开发与验证

```bash
python -m pip install -r requirements.txt ruff==0.15.17
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
```

本地验证使用 Python 3.12.11、PyTorch 2.15.0、Spandrel 0.4.2，26 项 CPU 回归通过。
测试使用真实 CPU Tensor 和受控的模型/ComfyUI 替身，覆盖输入输出范围、重采样、关键点映射、
遮罩选择、旧接口和异常清理；不下载权重或提交 GPU 任务。真实模型验证应在隔离测试卡执行。
GitHub Actions 仅提供手动检查入口，固定使用自建 Linux x86_64 Runner；发布时尚未确认新仓 Runner 准入。

## 许可

节点代码：[GPL-3.0-only](LICENSE)。来源及外部依赖说明见 [NOTICE](NOTICE)。
