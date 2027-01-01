# H3-Latent-Reference-Continued (unified, experimental)
Node ID: CgzgH3SamplingSupervision. Category: Cgzg/H3.

## 模式
- full_hard：原版 direct 前硬续接算法，建立 native mask，返回原 sampler。
- full_supervision（默认）：原版每步带噪历史投影。refresh_strength=1 为完整投影。
- custom：前 supervision_steps 次实际模型评估运行原版监督，之后切换 native hard phase。默认2，0等价全硬，大于等于实际步数等价全监督。full_hard 忽略 refresh_strength。audio_feather_ticks 默认8，0全锁音频。

## 接线
current_latent 接本段 H3 AV latent（也可先过 Tail-Continued）；continued_latent 接上一段同分辨率、同批次的最终 AV latent；sampler 接原生 Euler 或 T8 DualClockSampler 的 SAMPLER。
输出 latent 和 sampler 接 SamplerCustomAdvanced；原始 SIGMAS、NOISE 和 BasicGuider 不变。T8 patched MODEL 接 BasicGuider 且 audio_scale=1。各采样阶段使用对应前一段 latent。trim_frames 用于最终裁剪重叠，39帧以124帧为例剩85帧。无需重建 SIGMAS。

## 实现及限制
监督模式不添加前缀硬遮罩，逐步按实际 sigma 注入历史，保留原 Euler 更新，终点强制恢复干净视频前缀。混合模式在切换点重建原生 H3 视频/音频遮罩条件，临时替换当前 KSampler 的历史锚点和 CFGGuider 的运行时 model_conds，完成调用后恢复；沿原 SIGMAS 继续。精确硬锁区恢复，软音频区域沿原生羽化规则。无需额外模型评估或 VAE，不修改原 CONDITIONING。
只支持 standard Euler / T8 dual_clock_euler 的监督/混合，flow sigma 严格降序至0；不能叠加与前缀相交的旧遮罩或另一动态 mask 函数。非重叠尾遮罩可保留。运行接口不适配时明确报错。未在真实 GPU/ComfyUI 完成采样测试，不保证无接缝或动作准确。
Upstream context:
- https://github.com/T8mars/comfyui-minimax-h3-audio-T8/blob/main/h3_t8/sampling.py
- https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/samplers.py
- https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/model_base.py
