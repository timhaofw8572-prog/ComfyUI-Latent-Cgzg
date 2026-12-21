# ComfyUI-Latent-Cgzg

**v0.6.0-alpha | LTX 2.5 + MiniMax H3**

Latent saving, loading and audio-video continuation tools for ComfyUI, with model-specific modules and an experimental reference-guided H3 sampler wrapper.

## What's new

- MiniMax H3 latent Save, Load and Continued nodes.
- Separate `ltx25/`, `h3/` and `h3_samplingsupervision/` modules; existing LTX node IDs are retained.
- Save/Load supports paths surrounded by matching single or double quotes. New saves exclude temporary `noise_mask` while preserving the full sampled clip (including overlap) and supported metadata.
- **H3-Latent-Reference-Continued**: experimental per-step, sigma-aware projection of historical AV latents without adding a continuation hard mask. Supports native Euler and T8 `dual_clock_euler` under the documented restrictions. Does not modify reference conditioning or add model evaluations.

## Installation

In `ComfyUI/custom_nodes`:

```bash
git clone https://github.com/timhaofw8572-prog/ComfyUI-Latent-Cgzg.git
```

Restart ComfyUI. Existing Git installs can update from the repository using `git pull` after backing up local changes. Do not keep a second copy under `custom_nodes`.

## Nodes

| Node | Purpose |
|---|---|
| LTX2.5-Latent-Save / Load / Continued | Native LTX 2.5 latent I/O and hard-mask continuation. |
| H3-Latent-Save / Load / Continued | Native H3 latent I/O and hard-mask continuation. |
| H3-Latent-Reference-Continued | Experimental sampler supervision for reference-guided H3 continuation. |

The native Continued nodes retain `direct`, `first_frame_repair` and `context_reencode` modes. The VAE-based H3 modes are experimental. See the model-specific READMEs: [LTX 2.5](ltx25/README.md), [H3](h3/README.md), [H3 sampling supervision](h3_samplingsupervision/README.md).

## H3 sampling supervision quick start

1. Connect the original current H3 AV latent and the previous sampled latent (from Load) to the supervision node. The original current latent also goes into the T8 DualClockSampler when used.
2. Feed the T8 or native Euler SAMPLER into the supervision node. Connect its `latent` and `sampler` outputs to SamplerCustomAdvanced. Keep the original SIGMAS, noise and conditioning connections.
3. For T8 dual-clock, connect the **patched MODEL output from T8 to BasicGuider**. The wrapper requires audio_scale=1 to prevent double scaling.
4. Start with `overlap_frames=39`, `audio_feather_ticks=8`, `refresh_strength=1.0`. With a 124-frame segment at 24 fps, trim the overlapping 39 frames when assembling subsequent segments, leaving 85 new frames.

Supported schedules descend to sigma=0; use only the compatible Euler variants and matching AV geometry described in the supervision README. This is not a guarantee of seamless motion or exact decoded pixel equality. The H3 reference-guided approach has preliminary author-reported sampling results; full continuation quality and broad runtime compatibility remain under evaluation. No new dependency is introduced by the wrapper itself.

Development environment: RTX 4060 Laptop (8 GB), 16 GB RAM, ComfyUI 0.48.1, Python 3.13.11. Actual resource requirements depend on model and workflow.

License: GPL-3.0. Acknowledgements: ComfyUI, Lightricks/LTX-2, H3 Motion Context and T8 H3 audio tooling.

---

## 中文说明

**v0.6.0-alpha — LTX2.5 / MiniMax H3 / Experimental H3 Sampling Supervision**

独立的 Latent 保存、加载与原生硬遮罩续接工具。每种模型独立维护。原版硬遮罩续接不修改模型、CONDITIONING 或采样器；新增 H3 监督续接通过包装兼容采样器进行逐步历史投影。三种续接模式均保留，H3 的 VAE 修复模式仍属实验功能。

## 本目录说明

| 名称 | 作用 |
|---|---|
| `__init__.py` | 汇总注册所有模型的节点类与显示名称。 |
| `ltx25/` | LTX2.5 专属实现。 |
| `h3/` | MiniMax H3 专属实现。 |
| `h3_samplingsupervision/` | H3 参考引导续接（实验性采样器包装）。 |
| `README.md` | 项目简介、安装与本目录说明。 |
| `LICENSE` | GPL-3.0 许可证。 |

## 安装

完整源码包，无需旧版文件。关闭 ComfyUI 后，将本目录放入 `ComfyUI/custom_nodes/`，重启。新安装不需要额外安装旧版 Cgzg。

升级已有 Git 项目时，先备份到 `custom_nodes` 外部；将本包的 `__init__.py`、三个实现目录、README 与 pyproject.toml 复制到原项目中。确认移除根目录原先的六个 `ltx25_latent_*.py`（已有备份），保留 `.git`、原有工作流及 GitHub 发布配置。不要把旧版备份留在 `custom_nodes` 内，以免重复注册。不要删除旧仓库的 `.git`。

## 使用

Save/Load 路径支持纯路径或一对最外层英文单引号、双引号；路径内部的空格与引号不修改，空路径报错。

Save 默认保存完整本段 latent（包含已有重叠上下文）及原有必要元数据，不保存 noise_mask，不改变输入 latent 或节点接口。Load 仍兼容旧版带遮罩文件；新文件不恢复历史遮罩。

在节点菜单搜索 `Cgzg/LTX2.5` 或 `Cgzg/H3`。每种模型均提供 Save、Load、Continued 三个节点。保存上一段采样后的 latent，再将历史 latent 与本段 latent 接入 Continued；使用原有 CONDITIONING 和采样器，解码后在工作流中裁除重叠帧。LTX 原有节点 ID、接口和 SafeTensors 文件格式不变。

H3 采用原生24fps时间网格；默认39帧交接。若需要音频也完全硬锁定，将 `audio_feather_ticks` 设置为0。VAE修复模式需要兼容的模型VAE；不同模型的 latent 不可混用。

本版通过 CPU 张量和 SafeTensors 文件读写测试；模拟 VAE 测试不等于真实生成测试。H3 监督续接已由作者初步运行并观察到第一步参考动作跟随改善，但完整成片连续性、遮挡与多人交互尚未充分验证。其他组合的 GPU 兼容性仍需验证。

原项目：https://github.com/timhaofw8572-prog/ComfyUI-Latent-Cgzg

致谢：ComfyUI、Lightricks/LTX-2、seitanism/ComfyUI-H3-Motion-Context-MultiRef。

## H3 参考引导续接（实验版）

新增 `H3-Latent-Reference-Continued` 节点，逐步使用当前 sigma 对历史 latent 进行带噪投影，不新增续接硬遮罩。适用原生 Euler 与 T8 dual_clock_euler；T8 的 MODEL 输出必须接 BasicGuider。使用方法、限制与接线见 [监督采样说明](h3_samplingsupervision/README.md)。
