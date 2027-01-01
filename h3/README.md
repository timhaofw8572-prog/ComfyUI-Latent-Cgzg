# MiniMax H3

本目录公开注册 Save、Load、Tail-Continued；第四个 H3 节点 Reference-Continued 在 h3_samplingsupervision。
h3_latent_continued.py 是统一节点内部复用的原生前硬续接，不单独注册。

## 后硬续接 H3-Latent-Tail-Continued
current_latent 是本段，continued_latent 是参考段。默认 source_region=head，把已生成下一段的开头39帧写进当前段最后39帧；tail 则取参考段最后39帧。视频后缀硬遮罩，音频 audio_feather_ticks 默认0完全锁定，8对应从重叠区开头释放0.2秒。保留已有遮罩及其他未覆盖 latent；如果尾区与既有硬遮罩冲突且值不同则报错。
输出 latent -> 统一前续接 current_latent 或直接进 SamplerCustomAdvanced；输出 trim_tail_frames 是尾部裁剪长度。前续接全监督/混合时建议先做后硬续接，再把其 latent 接入统一前续接，确保前缀历史区域与尾部遮罩不重叠。
124帧同时约束前后39帧，名义上中间新增46帧。裁剪方式取决于拼接时两端相邻段是否保留重叠内容。模型/VAE 的实际像素及音频接缝仍需测试。

## Save
save_index=0 自动编号，>=1 指定编号；overwrite_existing 默认为 False。同号允许覆盖时原位替换。保存完整段，不保存 noise_mask。使用原 H3 SafeTensors 格式。
