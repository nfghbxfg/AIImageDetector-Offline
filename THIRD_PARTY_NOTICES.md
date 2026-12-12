# 第三方声明

本项目的源码采用 Apache-2.0，但应用运行时使用的**模型权重**与**第三方库**各自的许可证独立生效，且不在本项目源码许可范围内。请在使用（尤其是商业使用）前自行核对原始仓库的最新声明。

## 模型权重许可证

| 模型 ID | 许可证 | 说明 |
| --- | --- | --- |
| mirage_siglip2 | Apache-2.0 | HF 镜像站下载 |
| lpx_swinv2 | unspecified | 原始仓库未标注，谨慎商用 |
| capcheck_vitb | Apache-2.0 | HF 镜像站下载 |
| deepfake_v2 | unverified | 许可证未核实，谨慎商用 |
| community_vits384 | MIT | HF 镜像站下载 |
| distilled_vits | MIT | HF 镜像站下载 |
| ai_vs_df_vs_real | Apache-2.0 | HF 镜像站下载 |
| resnet50 | Apache-2.0 | HF 镜像站下载 |
| convnext_t | Apache-2.0 | HF 镜像站下载 |
| mesmer（6 组件） | CC-BY-NC-SA-4.0 | **非商业、相同方式共享** |
| sdxl_detector | CC-BY-NC-3.0 | 非商业 |
| ateeqq_siglip | Apache-2.0 | 导入 |
| umm_vitb | CC-BY-ND-4.0 | 禁止演绎 |
| nyuad_vitb | Apache-2.0 | 导入 |
| prithiv_siglip2 | Apache-2.0 | 导入 |
| univfd | MIT | 导入 |
| npr / nahrawy_swint | unspecified | 原始仓库未标注 |
| openfake_swinv2 | unknown | 原始仓库未明确标注 |
| dinov2_deepfake | Apache-2.0 | 导入 |
| trufor | GRIP-UNINA nonprofit | 研究/非营利用途 |
| smogy_swinb | CC-BY-NC-4.0 | 已退役，不再分发 |

Mesmer 模型来自 mesmertech 官方仓库，社区 ONNX 转换版来自 WeReCooking。其 `fusion.json` / `policy.json` 一并随本项目内置，版权归原作者。

## 第三方库

- ONNX Runtime Android（Microsoft，MIT）
- AndroidX Core / Activity Compose / Lifecycle / Navigation（Apache-2.0）
- Jetpack Compose / Material3（Apache-2.0）
- Kotlin coroutines（Apache-2.0）
- JUnit 4（EPL-1.0，仅测试）

## 素材

应用图标为项目原创占位图。所有研究文档（`docs/`）为本项目作者撰写。

> 本声明按现状提供。若某模型许可证信息有误，请以原始仓库为准；发现问题欢迎提交 Issue 更正。
