# ComfyUI-Latent-Cgzg

**v0.7.0-alpha | H3 Hybrid & Tail Continuation**

A latent saving, loading and audio-video continuation toolkit for ComfyUI, supporting MiniMax H3 and LTX 2.5.

适用于 ComfyUI 的音视频 Latent 保存、加载与长视频续接工具，支持 MiniMax H3 和 LTX 2.5。

## Features / 主要功能

- Latent saving and loading / Latent 保存与加载
- Native hard continuation / 原生硬续接
- Reference-guided continuation / 监督续接
- Hybrid continuation / 混合续接
- Backward continuation / 反向续接
- Bidirectional video generation / 双向约束视频生成

## Installation / 安装

Clone into the `ComfyUI/custom_nodes` directory.

在 `ComfyUI/custom_nodes` 目录下执行：

```bash
git clone https://github.com/timhaofw8572-prog/ComfyUI-Latent-Cgzg.git
```

Restart ComfyUI. No additional dependencies are required.

重启 ComfyUI，无需安装额外依赖。

To update / 更新：

```bash
git pull --ff-only
```

## Nodes / 节点列表

| Node | Function / 功能 |
|---|---|
| H3-Latent-Save | Save H3 audio-video latents / 保存 H3 音视频 Latent |
| H3-Latent-Load | Load historical H3 latents / 加载 H3 历史 Latent |
| H3-Latent-Reference-Continued | Hard, supervised and hybrid continuation / 硬续接、监督续接与混合续接 |
| H3-Latent-Tail-Continued | Backward hard continuation / 后硬续接 |
| LTX2.5-Latent-Save | Save LTX 2.5 latents / 保存 LTX 2.5 Latent |
| LTX2.5-Latent-Load | Load historical LTX 2.5 latents / 加载 LTX 2.5 历史 Latent |
| LTX2.5-Latent-Continued | Native LTX 2.5 continuation / LTX 2.5 原生续接 |

---

## 1. Latent Save & Load / Latent 保存与加载

Save the sampled latent directly instead of decoding and re-encoding the video. Audio, video and historical overlap regions are preserved.

直接保存采样后的 Latent，无需将视频解码后重新编码，保留视频、音频及完整历史重叠区域。

- Automatic and manual numbering / 自动与手动编号
- Overwrite protection / 覆盖保护
- SafeTensors format / SafeTensors 文件格式
- No additional quantization / 无额外量化

Saved latents can be reused for subsequent video segments or corresponding sampling stages.

保存的 Latent 可用于后续视频片段或对应采样阶段的续接。

---

## 2. H3-Latent-Reference-Continued

### H3 Forward Continuation / H3 正向续接

This node provides three continuation modes, each balancing historical consistency and reference conditioning differently.

该节点提供三种续接模式，在历史画面连续性和新参考条件响应能力之间进行不同的取舍。

### Full Hard / 全程硬续接

`continuation_mode = full_hard`

Copies the previous segment's ending into the current segment's beginning and protects it using the native H3 hard mask throughout sampling.

将上一段视频末尾的 Latent 复制到当前视频开头，并在整个采样过程中使用 H3 原生硬遮罩保护历史区域。

**Advantages / 优点**

- Strong historical consistency.
- Stable overlap regions.
- Suitable for continuous video extension.

- 历史 Latent 一致性较高。
- 重叠区域稳定。
- 适合连续延长视频。

**Disadvantages / 缺点**

The native hard mask changes the model's effective mask conditioning and may restrict its response to new reference images, motions or conflicting conditions.

硬续接会引入原生遮罩条件，限制模型对历史区域的重新计算，可能影响模型对新参考图、参考动作及其他条件的响应。

---

### Full Supervision / 全程监督续接

`continuation_mode = full_supervision`

Instead of adding a hard prefix mask, this mode projects historical latents into the current sampling state according to the current sigma at every model evaluation.

不添加前缀硬遮罩，而是在每次模型评估前，根据当前 sigma 对历史 Latent 进行带噪投影，持续监督采样过程。

**Advantages / 优点**

- No additional hard prefix mask conditioning.
- More freedom for motion generation.
- Better potential responsiveness to reference conditions.

- 不引入额外的前缀硬遮罩条件。
- 保留较高的动作生成自由度。
- 有利于模型响应新参考条件。

**Disadvantages / 缺点**

Since the historical region is not protected by a native hard mask throughout sampling, the generated region may not fully match the restored historical region. Visual jumps or motion discontinuities may occur near the transition.

由于采样过程中缺少全程原生硬锁定，新生成区域可能与最终恢复的历史区域不够协调，交接位置可能出现画面跳变或动作不连续。

---

### Custom / 混合续接

`continuation_mode = custom`

Hybrid continuation combines reference-guided supervision during early sampling with native hard continuation during later sampling.

混合续接结合前期监督续接与后期原生硬续接。

```text
Early Sampling          Later Sampling

Reference Supervision → Native Hard Lock

前期监督续接           → 后期硬续接
```

For example, in a 12-step Euler sampling process:

例如，12 步 Euler 采样：

```text
Step 01-02 : Supervision
Step 03-12 : Hard Continuation
```

Early supervised sampling allows the model to establish motion and respond to reference conditions.

Later hard continuation locks the historical region to improve overlap consistency.

前期通过监督续接，使模型能够较充分地响应参考条件并建立整体动作结构。

后期切换至原生硬续接，锁定历史区域，以提高交接区域的一致性。

**Advantages / 优点**

- Balances motion generation and historical consistency.
- Reduces the limitations of full hard continuation.
- Aims to reduce transition jumps from full supervision.
- No additional model evaluations.

- 兼顾动作生成与历史连续性。
- 缓解全程硬续接对参考条件的限制。
- 旨在减少全程监督续接的交接跳变。
- 不增加额外模型评估次数。

Hybrid continuation is a compromise between the two methods and remains experimental.

混合续接是两种方式之间的折中方案，目前仍属于实验性功能。

### Comparison / 模式对比

| Feature / 特性 | Full Hard | Full Supervision | Hybrid |
|---|---|---|---|
| Hard lock / 硬锁定 | Full / 全程 | No / 无 | Later / 后期 |
| Generation freedom / 生成自由度 | Limited / 受限 | Higher / 较高 | Balanced / 折中 |
| Reference response / 参考条件响应 | May be restricted / 可能受限 | More flexible / 较灵活 | Balanced / 折中 |
| Transition jumps / 交接跳变 | Lower tendency / 相对较低 | Possible / 可能出现 | Aims to reduce / 旨在减少 |

These comparisons describe the design and expected behavior, not universal benchmark results.

以上为设计机制与预期效果对比，不代表所有工作流的实测结论。

### Recommended Settings / 推荐测试参数

```text
continuation_mode   = custom
overlap_frames      = 39
supervision_steps   = 2
refresh_strength    = 1.0
audio_feather_ticks = 8
```

Adjust supervision_steps according to the total sampling steps and video content.

可根据总采样步数及视频内容调整监督步数。

---

## 3. H3-Latent-Tail-Continued

### Backward Continuation / 后硬续接

Copies the reference segment's beginning or ending into the current segment's ending and protects it using a native hard mask.

将参考视频的开头或末尾 Latent 复制到当前视频的结尾，并进行硬遮罩保护。

**Applications / 用途**

- Backward video extension / 反向延长视频
- Fixed ending generation / 固定结尾生成
- Connecting two existing clips / 连接两个已有视频片段
- Bidirectional continuation / 双向续接

### Bidirectional Generation / 双向约束生成

Combine forward and backward continuation to generate the missing content between two existing segments.

结合正向续接与后硬续接，在两个已生成片段之间生成过渡内容。

```text
Previous Clip                      Next Clip
      |                                |
      v                                v
[ Front Context | New Content | Tail Context ]
```

Example / 示例：

```text
Total Frames : 124

Front Context : 39 frames
New Content   : 46 frames
Tail Context  : 39 frames
```

When combining both nodes, apply tail continuation first and ensure the front and rear overlap regions do not conflict.

同时使用两种节点时，应先进行后硬续接，并确保前后保护区域不冲突。

---

## 4. LTX2.5-Latent-Continued

Supports three native hard continuation modes.

支持三种原生硬续接模式。

| Mode | Description / 说明 |
|---|---|
| direct | Direct latent inheritance without VAE re-encoding / 直接继承 Latent，无需 VAE 重编码 |
| first_frame_repair | Re-encode the transition's first frame / 重新编码交接首帧 |
| context_reencode | Re-encode the entire overlap region / 重新编码整个重叠区域 |

Existing LTX 2.5 node IDs and example workflows are preserved.

保留原有 LTX 2.5 节点 ID 和示例工作流。

---

## Usage / 使用方法

For H3 forward continuation:

H3 正向续接基本接线：

```text
Previous Latent → continued_latent
Current Latent  → current_latent
Original Sampler → sampler

H3-Latent-Reference-Continued
             |
             | latent + sampler
             v
    SamplerCustomAdvanced
```

Keep the original NOISE, SIGMAS and conditioning connections.

保持原有 NOISE、SIGMAS 及条件连接不变。

Supervised and hybrid continuation currently support native Euler and T8 DualClock Euler. The sigma schedule must end at zero.

监督与混合续接目前支持原生 Euler 和 T8 DualClock Euler，SIGMAS 必须严格递减并最终到达 0。

For T8, connect its patched MODEL to BasicGuider, use the original current latent for T8, and keep audio_scale at 1.

使用 T8 时，将原始本段 Latent 接入 T8，其 MODEL 输出连接 BasicGuider，并保持 audio_scale = 1。

For a 124-frame segment with a 39-frame overlap, trim 39 repeated frames when assembling the next segment, leaving 85 new frames.

对于每段 124 帧、重叠 39 帧的工作流，拼接后续视频时裁除重复的 39 帧，并保持音画同步，保留 85 帧新内容。

## Compatibility / 兼容性

The old H3-Latent-Continued node has been merged into H3-Latent-Reference-Continued.

旧版 H3-Latent-Continued 已整合至 H3-Latent-Reference-Continued，旧工作流可使用 full_hard 模式替代，并连接 SAMPLER。

H3 and LTX 2.5 latents are not interchangeable.

H3 与 LTX 2.5 的 Latent 不可混用。

## Status / 开发状态

This is an experimental alpha release. Basic registration and logic tests have passed. Full GPU compatibility and video continuation quality require further testing.

当前为实验性 Alpha 版本，已通过基础节点注册与逻辑测试，完整 GPU 兼容性和视频续接质量仍需进一步验证。

## License / 许可证

GPL-3.0

## Acknowledgements / 致谢

- ComfyUI
- Lightricks / LTX-2
- MiniMax H3
- H3 Motion Context
- T8 H3 Audio Tooling
