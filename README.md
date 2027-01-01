# ComfyUI-Latent-Cgzg

**v0.7.0-alpha | LTX 2.5 & MiniMax H3**

A modular audio-video latent continuation toolkit for ComfyUI, supporting native hard-mask continuation, reference-guided sampling supervision, hybrid continuation and backward continuation.

面向 ComfyUI 的音视频 Latent 保存、加载与长视频续接工具，支持 LTX 2.5 和 MiniMax H3。

无需训练额外模型，在 Latent 空间中实现跨视频片段的历史信息继承、正向续接、反向续接及分段生成。

---

## Installation / 安装

进入 ComfyUI/custom_nodes 目录，执行：

```bash
git clone https://github.com/timhaofw8572-prog/ComfyUI-Latent-Cgzg.git
```

重启 ComfyUI。

已有用户可在插件目录中执行：

```bash
git pull --ff-only
```

无需新增第三方依赖，使用 ComfyUI 已有的 PyTorch 和 SafeTensors 环境。

请勿同时安装多个版本的本插件。

---

## Nodes / 节点总览

当前版本共提供 7 个节点。

| Node | Function / 功能 |
|---|---|
| H3-Latent-Save | 保存 H3 音视频 Latent |
| H3-Latent-Load | 加载历史 H3 Latent |
| H3-Latent-Reference-Continued | H3 硬续接、监督续接及混合续接 |
| H3-Latent-Tail-Continued | H3 后硬续接、反向续接 |
| LTX2.5-Latent-Save | 保存 LTX 2.5 Latent |
| LTX2.5-Latent-Load | 加载历史 LTX 2.5 Latent |
| LTX2.5-Latent-Continued | LTX 2.5 三种原生硬续接模式 |

---

# MiniMax H3

## 1. H3-Latent-Save

保存采样完成后的整段 H3 音视频 Latent。

主要功能：

- 同时保存视频和音频 Latent。
- 保留完整片段，包括历史重叠区域。
- 自动编号或指定编号。
- 支持覆盖保护。
- 使用 SafeTensors 文件格式。
- 不进行额外量化。
- 不保存临时 noise_mask。

可以在完成第一段视频采样后保存 Latent，用于后续视频生成，也可以保存不同采样阶段的 Latent，供对应阶段续接使用。

## 2. H3-Latent-Load

从磁盘加载已保存的历史 Latent。

通过路径、文件名前缀和编号选择历史文件，也支持兼容的 H3 Motion Context AV 文件路径。

无需先将视频解码再重新编码，即可直接继承历史 Latent 信息。

## 3. H3-Latent-Reference-Continued

本项目的核心 H3 正向续接节点。

将上一段视频末尾的音视频 Latent 作为当前片段的历史上下文，支持三种不同的续接策略。

### 3.1 Full Hard — 全程硬续接

continuation_mode = full_hard

将上一段视频末尾的 Latent 复制到当前视频的开头，并通过 H3 原生 noise_mask 对重叠区域进行硬保护。

采样过程中，历史视频区域保持锁定，新区域继续生成。

优点：

- 历史 Latent 保持稳定。
- 重叠区域一致性较高。
- 不需要额外模型推理。
- 适合稳定延长已有视频。

缺点：

- 原生硬遮罩会改变模型实际接收的遮罩条件。
- 历史区域无法充分参与新的生成过程。
- 当历史内容与当前参考动作发生冲突时，可能影响模型对新条件的响应。
- 在复杂动作转换、多人物交互等场景中可能限制生成自由度。

这里的条件影响主要指模型内部的遮罩条件与生成约束，而不是直接修改用户输入的提示词或参考图。

### 3.2 Full Supervision — 全程监督续接

continuation_mode = full_supervision

区别于传统硬续接，该模式不额外引入前缀硬遮罩。

在每次模型评估前，依据当前 sigma 和实际采样噪声，对历史 Latent 进行带噪投影，使当前生成状态持续受到历史信息监督。

最终采样完成时，再恢复需要保护的历史 Latent。

优点：

- 不新增前续接硬遮罩条件。
- 保留模型原有的生成空间。
- 有利于模型响应当前参考图、参考动作和提示词。
- 更适合存在明显动作变化的续接任务。
- 不增加额外模型评估次数。

缺点：

- 缺少贯穿整个采样过程的原生硬锁定。
- 新生成区域可能与最终恢复的历史区域不够协调。
- 在交接位置可能出现画面跳变、动作不连续或音频接缝。
- 实际效果对模型、参考条件和采样参数较为敏感。

### 3.3 Custom — 混合续接（推荐尝试）

continuation_mode = custom

混合续接结合监督续接与原生硬续接的特点：

第一阶段：监督续接。

在采样初期，通过 sigma-aware 历史投影引导生成，使模型能够较充分地响应当前参考条件，并建立整体运动结构。

第二阶段：原生硬续接。

在指定的模型评估次数后，切换至 H3 原生硬遮罩机制，锁定历史区域并继续完成剩余采样。

例如，12 次 Euler 模型评估：

```text
Step 1-2   : Reference-guided supervision
Step 3-12  : Native hard continuation
```

整个过程沿原有 SIGMAS 连续执行，无需重新开始采样。

优点：

- 兼顾历史连续性与参考动作跟随能力。
- 缓解全程硬续接对生成自由度的限制。
- 旨在降低全程监督续接的交接跳变风险。
- 支持自定义监督阶段长度。
- 不增加额外模型评估次数。

缺点：

- 切换阶段可能造成采样状态变化。
- 需要根据采样步数和具体视频内容调整参数。
- 对 ComfyUI 和 H3 采样器内部接口有兼容性要求。
- 目前仍属于实验性功能。

混合续接是连续性与生成自由度之间的折中方案，而不是在所有场景下都优于其他两种模式。

### Comparison / 三种模式对比

| 特性 | Full Hard | Full Supervision | Custom |
|---|---|---|---|
| 历史保护 | 全程硬锁 | 逐步监督、终点恢复 | 后期硬锁 |
| 原生前缀遮罩 | 全程引入 | 不新增 | 后期引入 |
| 生成自由度 | 相对较低 | 相对较高 | 折中 |
| 参考条件响应 | 可能受硬锁限制 | 保留较多自由度 | 兼顾两者 |
| 交接跳变 | 相对较低 | 可能出现 | 旨在降低 |
| 推荐场景 | 稳定视频延长 | 复杂动作续接 | 综合续接任务 |

上述对比说明的是机制和预期效果，并非完整的量化对照实验结论。

### Parameters / 参数说明

| 参数 | 默认值 | 说明 |
|---|---|---|
| overlap_frames | 39 | 历史重叠视频帧数 |
| continuation_mode | full_supervision | 续接模式 |
| supervision_steps | 2 | 混合模式下的初始监督评估次数 |
| refresh_strength | 1.0 | 历史投影强度，仅用于监督阶段 |
| audio_feather_ticks | 8 | 音频交接区域的羽化长度 |

H3 使用原生 24fps 视频时间网格与 40Hz 音频时间网格。

39 帧对应 12 个视频 Latent 时间单元和 65 个音频 Latent 时间单元。

音频羽化参数为 8 时，对应约 0.2 秒的交接过渡；设置为 0 时，完全锁定历史音频重叠区域。

### Recommended Settings / 推荐测试参数

```text
overlap_frames     = 39
continuation_mode  = custom
supervision_steps  = 2
refresh_strength   = 1.0
audio_feather_ticks = 8
```

supervision_steps = 0 等价于全程硬续接。

supervision_steps 大于或等于实际模型评估次数时，等价于全程监督续接。

以上为初始测试参数，并非所有工作流的最优参数。

---

## 4. H3-Latent-Tail-Continued

H3 独立后硬续接节点。

与普通正向续接不同，该节点用于约束当前视频的结尾。

可以将一段已生成视频的开头 Latent 复制到当前视频的末尾，并进行原生硬遮罩保护。

主要用途：

- 反向延长视频。
- 提前固定视频结尾。
- 补全两个已生成片段之间的内容。
- 实现首尾双向约束的视频生成。

### Parameters

| 参数 | 默认值 | 说明 |
|---|---|---|
| overlap_frames | 39 | 尾部重叠帧数 |
| source_region | head | 从参考片段开头或末尾提取 Latent |
| audio_feather_ticks | 0 | 音频羽化长度 |

source_region = head：使用参考视频的开头。

source_region = tail：使用参考视频的末尾。

### Bidirectional Continuation / 双向续接

```text
Previous Clip                     Next Clip
      |                               |
      v                               v
[ Front Context | New Content | Tail Context ]
```

以 124 帧视频、前后各 39 帧重叠为例：

```text
39 frames locked
46 frames generated
39 frames locked
```

通过前后两个历史约束生成中间过渡内容。

如同时使用后硬续接和正向监督或混合续接，应先连接后硬续接节点，再连接正向续接节点，并确保两个保护区域不发生冲突。

---

# LTX 2.5

## 5. LTX2.5-Latent-Save

保存采样后的 LTX 2.5 视频或音视频 Latent。

支持完整片段保存、历史重叠区域保留、自动编号、指定编号及覆盖保护。

## 6. LTX2.5-Latent-Load

通过文件路径、前缀和编号读取历史 Latent，供后续采样与续接使用。

## 7. LTX2.5-Latent-Continued

LTX 2.5 原生硬续接节点，保留以下三种模式：

| Mode | Description |
|---|---|
| direct | 直接继承历史 Latent，不进行 VAE 重编码 |
| first_frame_repair | 对交接首帧进行 VAE 修复，其余区域继承历史 Latent |
| context_reencode | 重新编码整个历史交接区域 |

direct 模式速度较快，不需要额外 VAE 操作。

first_frame_repair 和 context_reencode 可以用于处理交接区域的编码差异，但需要额外计算，也可能改变历史 Latent。

LTX 2.5 的合法视频重叠长度遵循 8n+1 的时间网格。

H3 与 LTX 2.5 的 Latent 格式不同，不可混用。

---

## Save / Load Usage

H3 和 LTX 2.5 的保存节点均支持：

- save_index = 0：自动递增编号。
- save_index >= 1：指定保存编号。
- overwrite_existing = False：禁止覆盖同名文件。
- overwrite_existing = True：允许覆盖指定编号文件。

例如：

```text
H3_00001.safetensors
H3_00002.safetensors
H3_00003.safetensors
```

Load 节点的 index 参数对应保存时的文件编号。

---

## Workflow / 工作流接线

### 第一段视频

```text
SamplerCustomAdvanced
        |
        v
   H3-Latent-Save
```

### 后续视频

```text
H3-Latent-Load -----> continued_latent
Current Latent -----> current_latent
Original Sampler ---> sampler

H3-Latent-Reference-Continued
        |
        |-- latent
        |-- sampler
        v
SamplerCustomAdvanced
```

续接节点输出的 latent 和 sampler 均应连接到 SamplerCustomAdvanced。

原有 NOISE、SIGMAS、BasicGuider 和其他条件连接保持不变。

对于 T8 DualClockSampler，原始本段 Latent 也应连接到 T8 节点；T8 输出的 patched MODEL 必须连接至 BasicGuider，并确保 audio_scale = 1。

监督续接和混合续接目前支持：

- Native Euler
- T8 DualClock Euler

SIGMAS 必须严格递减并最终到达 0。

### Long Video Generation / 长视频生成

以每段 124 帧、重叠 39 帧为例：

```text
Clip 1: 124 frames
Clip 2:  85 new frames
Clip 3:  85 new frames
Clip 4:  85 new frames
```

拼接后续片段时，需要裁除对应的 39 帧重复历史区域，并保持音视频时间对齐。

---

## Compatibility / 兼容性

旧版 H3-Latent-Continued 节点已整合至 H3-Latent-Reference-Continued。

旧工作流需要替换为新节点并使用 full_hard 模式，同时补充 SAMPLER 连接。

原有 LTX 2.5 节点 ID 和示例工作流保持不变。

节点详细说明：

- [H3](h3/README.md)
- [H3 Sampling Supervision](h3_samplingsupervision/README.md)
- [LTX 2.5](ltx25/README.md)

---

## Validation & Limitations

本版本属于实验性 Alpha 版本。

已完成源码语法检查、模拟依赖下的节点注册检查、文件编号及覆盖保护测试，以及混合续接切换逻辑测试。

不同模型、工作流、GPU 环境下的实际生成质量仍需进一步验证。

不保证所有场景均能实现无缝续接，也不保证 Latent 一致等同于解码后像素完全一致。

## License

GPL-3.0

## Acknowledgements

- ComfyUI
- Lightricks / LTX-2
- MiniMax H3
- H3 Motion Context
- T8 H3 Audio Tooling
