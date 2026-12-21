# MiniMax H3

H3 独立实现。原生24fps、音频40Hz；联合续接支持39、90、141等帧数，提供可调音频渐变。两种 VAE 修复模式为实验功能。

## 本目录文件

| 文件 | 作用 |
|---|---|
| `__init__.py` | 注册本模型的三个节点和显示名称。 |
| `h3_latent_save.py` | 保存节点接口，调用文件读写模块。 |
| `h3_latent_load.py` | 加载节点接口，按路径和编号读取 latent，并处理缓存标识。 |
| `h3_latent_continued.py` | 续接节点接口，协调时间换算、模式调度和硬遮罩。 |
| `h3_latent_continued_direct.py` | 直接截取并继承历史视频 latent，不调用 VAE。 |
| `h3_latent_continued_first_frame_repair.py` | 重新编码交接首帧，其余历史 latent 直接继承。 |
| `h3_latent_continued_context_reencode.py` | 重编码完整交接区域，并提供 VAE 辅助函数。 |
| `h3_latent_io.py` | 路径、自动编号、SafeTensors 读写；保存时跳过 noise_mask，兼容旧文件。 |
| `h3_latent_utils.py` | 音视频张量结构、遮罩与历史区域替换的辅助逻辑。 |
| `h3_timing.py` | 视频与音频时间网格、合法交接长度及相关校验。 |
| `README.md` | 仅说明本目录的职责与文件。 |
