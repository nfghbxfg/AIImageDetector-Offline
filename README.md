# AIImageDetector-Offline

**完全离线的 Android AI 图像检测 / 取证应用。** 基于 ONNX Runtime 在本地运行 20+ 个公开检测模型，对图片给出六类标签判定、局部热点框（图中标注）、检测证据与不确定提示。模型不内置于 APK，应用内从 Hugging Face 镜像站下载，或导入自行转换的独立模型包；下载与导入均带 SHA-256 校验。

> 本项目为研究与取证辅助工具，判定结果仅供参考，不可作为司法或学术不端认定的唯一依据。

---

## 功能特性

- **六类判定**：完全生成 / AI 编辑 / AI 局部重绘 / 混合 / 真实未发现 / 无法确定
- **两层标签 + 证据档位**：主判据 + 同向佐证 + 取证解释，不做简单平均；能力不足时明确判「无法确定」
- **12 种检测模式**：极速、标准、精细、纯生成、编辑取证、人脸、Mesmer 专项、场景、细节、经典模型组、单模型对比、自定义组合
- **局部热点框**：Mesmer 与 TruFor 的可疑区域以纯色边框直接画在图片上（红框 / 青框）
- **完全离线推理**：图片不上传，模型下载后所有计算在本地完成
- **模型管理**：全部模型应用内断点续传下载（HF 镜像站 + GitHub 模型资产）、SHA-256 校验、删除确认
- **历史记录**：保存判定、分数与缩略图，原子写盘防止损坏

---

## 快速开始

### 1. 构建

需要 JDK 17、Android SDK（compileSdk 34，build-tools 34.0.0）。

```bash
cp local.properties.example local.properties
# 编辑 local.properties，写入你的 sdk.dir
./gradlew :app:assembleRelease
```

产物位于 `app/build/outputs/apk/release/`。签名是**可选**的：仓库不含私钥，未放置 `app/keystore/release.jks` 时使用 Android 默认 debug 签名即可安装；如需与已发布版本同签名覆盖安装，请自行准备密钥并设置环境变量 `AIDETECTOR_STORE_PASSWORD`、`AIDETECTOR_KEY_ALIAS`、`AIDETECTOR_KEY_PASSWORD`。

### 2. 准备模型

APK 不内置任何权重。首次使用进入「模型」页：

- **可下载模型（15 项）**：点「下载」，从 HF 镜像站获取，支持中断续传与哈希校验
- **自行转换模型（11 项）**：从 GitHub Release `models` 资产下载（本版起无需手动导入；导入同名文件仍作兜底）
- **Mesmer 专项**：需下载 6 个组件（PE-L 8bit + PE-G 四段 4bit + 线性头，约 1.62 GB）后统一推理

各模型的下载地址、大小与 SHA-256 均在 `app/src/main/assets/manifest.json`。

### 3. 检测

选择图片 → 选择模式 → 开始检测。结果页给出判定、置信档位、各模型分数、取证特征与局部热点框。

---

## 检测模式

| 模式 | 说明 |
| --- | --- |
| 极速筛查 | openfake + DINOv2，快速判断方向 |
| 标准检测 | openfake 主判据 + 多模型佐证，六类标签（默认） |
| 精细分析 | 增加 openfake 分块热点与局部证据 |
| 纯生成专项 | 五个生成检测器，含生成器归因 |
| 编辑取证 | TruFor det 判据 + loc 像素级定位框 |
| 人脸专项 | 双深伪模型整图判断，AI 阈值 0.75 |
| Mesmer 专项 | 双骨干五视图融合 + 局部热点（较慢，约 1.6 GB） |
| 场景专项 | 新闻/摄影与 SDXL 场景模型，参考结论 |
| 细节取证 | 高分辨率与纹理模型，辅以 NPR 重采样证据 |
| 经典模型组 | 经典 CNN/CLIP 六模型 + umm 反向对照，中位数融合 |
| 单模型对比 | 勾选模型逐一运行，不给综合结论 |
| 自定义组合 | 自选模型，至少含一个主判据 |

---

## 模型清单

完整字段见 `app/src/main/assets/manifest.json`。按来源分为三类：

**应用内下载（HF 镜像站，15 项）**：mirage_siglip2、lpx_swinv2、capcheck_vitb、deepfake_v2、community_vits384、distilled_vits、ai_vs_df_vs_real、resnet50、convnext_t、Mesmer 六组件（pel / peg_a~d / head）。

**独立模型包导入（11 项）**：openfake_swinv2、dinov2_deepfake、nyuad_vitb、nahrawy_swint、npr、trufor、sdxl_detector、ateeqq_siglip、umm_vitb、prithiv_siglip2、univfd。

**已退役**：smogy_swinb（被 Mesmer 替代；本地文件存在时可删除，删除后不再显示）。

> 各模型许可证不同，包含 Apache-2.0、MIT、CC-BY-NC-4.0、CC-BY-NC-SA-4.0、CC-BY-ND-4.0 及若干研究用途限制。**商用前请逐一核对** `THIRD_PARTY_NOTICES.md` 与原始仓库。

---

## 判定逻辑

核心在 `DecisionEngine.kt` 与各专项决策函数：

- 主判据 `openfake ≥ 0.5`，强证据 `≥ 0.85` 且 ≥1 个佐证可进高置信；主判据缺失时降级到 LPX 并下调置信
- 推理失败的模型输出会被排除，不按 0 分参与判定，避免把失败误判为「真实」
- Mesmer 作佐证用 0.9 阈值（其展示分 0.5 为不确定线），避免误计同向
- Mesmer 三档判定阈值取自官方 `policy.json`；局部热点为实验性功能，不影响整图结论
- TruFor 使用 `det` 作判据、`loc` 作定位图，二者来自同一次推理

---

## 目录结构

```
app/src/main/java/com/aidetector/offline/
  core/     判定引擎、ONNX 运行时、图像管线、Mesmer 引擎、取证特征、下载与安装
  data/     历史记录、ViewModel
  ui/       Compose 主题
  MainActivity.kt
app/src/main/assets/    manifest.json / fusion.json / policy.json
docs/                   阶段报告、模型检索与评测、融合实验、交付报告
app/src/test/           判定逻辑单元测试
```

---

## 验证

`./gradlew :app:testReleaseUnitTest` 运行 6 个判定逻辑单元测试，覆盖失败主判据不误判、强主判据单佐证高置信、LPX 降级等。

各模型的输入输出契约已用 `onnxruntime` 逐一校验；Mesmer 的 fp16 舍入与 numpy float16 逐值一致，端到端推理链已验证。详细证据见 `docs/`。

---

## 历史版本

已发布的 APK 位于 [Releases](https://github.com/nfghbxfg/AIImageDetector-Offline/releases)：

- **v1.9**（推荐）：全下载版，11 个自行转换模型改为 GitHub Release 直接下载，无需手动导入
- **v1.8**：画框版，热点图中标注 + 异步加速 + TruFor 定位
- **v1.1**：纯下载版空壳 APK（70 MB）
- v1.0：完整内置版（1.6 GB），体积过大未上传至 Releases；源码可自行构建
- v1.2–v1.7：中间修复/优化版本，打包时被新版本覆盖，未保留独立 APK；变更内容见 `CHANGELOG.md`

所有已发布 APK 同包名 `com.aidetector.offline`、同签名，versionCode 递增，可直接覆盖安装。

## 许可证

项目源码采用 **Apache License 2.0**（见 `LICENSE`）。第三方模型与依赖的许可证见 `THIRD_PARTY_NOTICES.md`，模型权重版权归各自作者所有。Mesmer 为 CC-BY-NC-SA-4.0（非商业、相同方式共享），请遵守其约束。

---

## 致谢

ONNX Runtime、Hugging Face 社区、各模型作者（OpenFake、DINOv2、TruFor、Mesmer 等）。
