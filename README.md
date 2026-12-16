ComfyUI-Latent-Cgzg

A latent saving, loading, and native audio-video continuation toolkit for ComfyUI.

Currently supports LTX 2.5, with a modular architecture designed for future model support and low-VRAM environments.

Version: v0.5.0-alpha

Features

- Latent saving and loading using SafeTensors.
- Support for video, audio, and combined audio-video latents.
- Native latent continuation with hard noise masks.
- Three independent continuation modes.
- Optional VAE-based boundary correction.
- Preservation of existing latents outside the continuation region.
- Support for multi-stage sampling workflows.
- Modular and extensible architecture.

Installation

Open a terminal in your ComfyUI/custom_nodes directory and run:

"git clone https://github.com/timhaofw8572-prog/ComfyUI-Latent-Cgzg.git"

Restart ComfyUI.

Alternatively, download this repository as a ZIP file and extract it into the custom_nodes directory.

Nodes

LTX2.5-Latent-Save

Saves latent tensors and supported metadata to SafeTensors files without additional tensor quantization.

- latent: Input latent.
- save_path: Destination directory.
- filename_prefix: File name prefix.

Files are automatically numbered, such as LTX25_00001.safetensors.

LTX2.5-Latent-Load

Loads previously saved Cgzg latent files.

- load_path: Directory containing the latent files.
- filename_prefix: File name prefix.
- index: File number.

Change the default directory to match your own environment.

LTX2.5-Latent-Continued

Prepares historical latent context for the next sampling segment.

- current_latent: Current segment latent.
- continued_latent: Previously generated latent.
- overlap_frames: Number of overlapping frames (1, 9, 17, 25, 33...).
- fps: Video frame rate.
- mode: Continuation mode.
- previous_video: Optional previous decoded video.
- video_vae: Video VAE for repair and re-encoding modes.
- audio_vae: Optional audio VAE for temporal alignment.

The continuation region is protected using a hard noise mask. The remaining latent region is preserved for subsequent sampling.

Continuation Modes

Mode| Description
direct| Directly inherits historical latents without additional VAE processing.
first_frame_repair| Re-encodes the first context frame and inherits the remaining historical latents.
context_reencode| Re-encodes the entire overlapping video region.

Basic Workflow

1. Generate the first video segment.
2. Save its sampled latent.
3. Load the historical latent.
4. Create the current segment latent.
5. Connect both latents to the Continued node.
6. Select the overlap length and continuation mode.
7. Sample and decode the new segment.
8. Remove the duplicated overlapping frames when assembling the final video.

Development Environment

- GPU: NVIDIA RTX 4060 Laptop GPU, 8GB VRAM
- RAM: 16GB
- ComfyUI: 0.48.1
- Python: 3.13.11

This project is designed with limited hardware resources in mind. Actual memory requirements depend on the model, resolution, video length, and sampling workflow.

Known Limitations

- This is an experimental alpha version.
- Seamless continuation is not guaranteed in every workflow.
- Long-duration continuation requires further testing.
- Audio-video temporal alignment requires further validation.
- Only LTX 2.5 is currently supported.
- The VAE repair modes currently target single-video batches.

Roadmap

- Latent integrity verification.
- Improved continuation quality.
- Better audio-video synchronization.
- Multi-stage sampling optimization.
- MiniMax H3 support.
- Additional video model support.

---

中文说明

ComfyUI-Latent-Cgzg 是一套面向 ComfyUI 的潜空间保存、加载与原生音视频续接工具包。

目前支持 LTX2.5，采用模块化设计，未来计划扩展至更多视频生成模型。

核心功能

- 使用 SafeTensors 保存和加载潜空间数据。
- 支持纯视频、纯音频及联合音视频 Latent。
- 原生 Latent 续接与硬遮罩保护。
- 三种独立续接模式。
- 可选 VAE 首格边界修正。
- 保留本段未参与续接的原始 Latent。
- 面向低显存环境及多阶段采样工作流设计。

三种续接模式

模式| 功能
direct| 直接继承上一段尾部 Latent，不额外调用 VAE。
first_frame_repair| 对交接区域首格进行 VAE 修正，其余历史 Latent 直接继承。
context_reencode| 对完整交接区域重新进行 VAE 编码。

三种模式均使用硬遮罩保护历史区域，由扩散模型完成后续内容的生成，不使用人工画面融合。

交接帧数遵循 LTX 的时间网格规则：1、9、17、25、33……

例如第一段49帧，第二段49帧，交接9帧，则第二段包含9帧历史上下文和40帧名义新增内容。

安装方法

在 ComfyUI/custom_nodes 目录下克隆本仓库，或者下载 ZIP 后解压至该目录，然后重启 ComfyUI。

节点分类：Cgzg/LTX2.5

开发目标

希望通过潜空间管理及原生续接机制，降低重复 VAE 编解码带来的开销，使有限显存的设备也能够实现灵活的分段视频生成。

本项目目前处于早期开发阶段，欢迎提交 Issue、测试反馈和改进建议。

致谢 / Acknowledgements

- "ComfyUI" (https://github.com/Comfy-Org/ComfyUI)
- "LTX-2" (https://github.com/Lightricks/LTX-2)
- "ComfyUI-H3-Motion-Context-MultiRef" (https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef)

License

GNU General Public License v3.0 (GPL-3.0).
