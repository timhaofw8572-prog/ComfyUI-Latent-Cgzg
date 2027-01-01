# ComfyUI-Latent-Cgzg

**v0.7.0-alpha.1 — 完整候选包 / Full candidate plugin**

Based on upstream commit e55246524de28f9898eb5c63be3b9ea1a27e3e7d (v0.6.0-alpha).
原项目：https://github.com/timhaofw8572-prog/ComfyUI-Latent-Cgzg

## 安装

1. 关闭 ComfyUI，将旧 `ComfyUI-Latent-Cgzg` 文件夹完整备份到 custom_nodes 外。
2. 解压完整目录至 `ComfyUI/custom_nodes/ComfyUI-Latent-Cgzg/`，根目录直接存在 `__init__.py`。不要在 custom_nodes 留第二份旧插件，不要叠加旧补丁。
3. 重启 ComfyUI，必要时刷新前端。无新增第三方依赖（使用原 ComfyUI 自带 PyTorch / SafeTensors）。
4. 若从 Git 工作副本升级，先备份，保留原 .git；本包是候选源码，尚未发布到 GitHub。

## 节点一览（7个）

| 节点 | 功能 |
|---|---|
| H3-Latent-Save | 保存整段 AV latent，自动/指定编号 |
| H3-Latent-Load | 按编号或文件加载 |
| H3-Latent-Reference-Continued | 前续接三模式（原监督节点 ID 不变） |
| H3-Latent-Tail-Continued | 独立后硬续接 |
| LTX2.5-Latent-Save | 保存整段 latent，自动/指定编号 |
| LTX2.5-Latent-Load | 编号加载 |
| LTX2.5-Latent-Continued | 原有 direct / first_frame_repair / context_reencode |

旧 H3-Latent-Continued 不再单独注册，VAE 修复模式不再作为 H3 公共节点选项。原直接硬续接算法保留为私有实现。旧 H3 硬续接工作流需要用 H3-Latent-Reference-Continued（full_hard）替换，并接好 SAMPLER。旧监督、后硬续接、Save/Load 的 ID 保持。旧 Early Ramp 控件移除。

## Save/Load
保存整个当前段（包括重叠区），不保存临时 noise_mask，不额外量化。原文件格式不变。路径支持匹配的首尾英文引号。
- save_index=0：按当前前缀最大编号+1。
- save_index>=1：指定编号，例如 H3_00003.safetensors。
- overwrite_existing=False：同号默认报错；True 且指定编号时可替换。自动编号始终不覆盖。
- Load 的 index 对应生成编号；不会因重叠区而改变编号。

## H3 续接
原生24fps/40Hz。39帧=12视频 latent 单元+65音频单元；也支持90、141等合法交接长度。
详见 [统一前续接](h3_samplingsupervision/README.md) 与 [后硬续接](h3/README.md)。SIGMAS、noise、CONDITIONING、BasicGuider 保持原线，T8 patched MODEL 必须接 BasicGuider，且监督模式使用支持的 Euler 调度。自定义2表示前2次模型评估监督，第3次起原生硬锁定，不重新启动 sigma。

## 验证 / Validation
合并自实际下载的上游完整源码，保留 LTX 模块及两个原有工作流示例。本地执行了源码编译、7个节点注册与控件检查（依赖模拟）、编号/文件写入逻辑及切换路由测试。未在真实 PyTorch/ComfyUI/H3/T8 GPU 环境执行生成；特别是混合模式的逐步原生 mask 切换仍待实测。若本机 API 不匹配会报错，不静默改成伪硬锁定。
License: GPL-3.0 (see LICENSE). Acknowledgements: ComfyUI, Lightricks/LTX-2, seitanism/ComfyUI-H3-Motion-Context-MultiRef and T8 H3 audio tooling.
