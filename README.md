# AIImageDetector-Offline

**完全离线的 Android AI 图像检测与取证应用。** 本应用基于 ONNX Runtime 在设备端运行 20 余个公开检测模型，对输入图像给出六类标签判定、局部热点框标注、检测证据与不确定性提示。APK 不内置模型权重；全部 26 个模型均可在应用内下载，下载过程支持断点续传与 SHA-256 校验。

当前版本 **2.1.1**：判定链、Mesmer 热力图与 TruFor 输出语义已与官方实现逐项对齐；模型下载支持「HF 镜像 + HF 主站」双链路自动回退。本版为全仓库复核修订。

**Languages**: 简体中文（本文件） · [English](README_EN.md)

> 本项目为研究与取证辅助工具。判定结果仅供参考，不应作为司法认定或学术不端认定的唯一依据。

---

## 功能特性

- **六类判定**：完全生成、AI 编辑、AI 局部重绘、混合、真实/未发现、无法确定。分类不依赖可选模型 NPR；整图全 AI 不会被误判为局部重绘。
- **分层判定机制**：采用主判据、同向佐证与取证解释三层融合，不进行简单平均；当模型能力不足时，明确输出「无法确定」。
- **12 种检测模式**：极速筛查、标准检测、精细分析、纯生成专项、编辑取证、人脸专项、Mesmer 专项、场景专项、细节取证、经典模型组、单模型对比、自定义组合。
- **局部热点标注**：Mesmer 与 TruFor 检出的可疑区域以纯色边框绘制于原图，分别为红色与青色。
- **完全离线推理**：图像数据不上传；模型下载完成后，全部计算均在本地执行。
- **模型管理**：支持应用内下载、SHA-256 校验、删除确认；网络异常时可通过本地导入同名文件作为兜底。
- **模型方向与投票**：反向模型（AUC<0.5）统一做 `1-p` 归一化；AUC≈0.5 或恒定高分的模型只展示不投票；组合共识按 AUC 加权。
- **官方功能对齐**：TruFor 的 `pred/conf/det/npp` 四路输出全部消费；元数据层检测 C2PA/JUMBF、IPTC DigitalSourceType、XMP 与生成器署名（信息性证据，不参与判定）。
- **历史记录**：保存判定结论、各模型分数与缩略图；采用原子写盘机制防止文件损坏。

---

## 快速开始

### 构建

构建环境要求 JDK 17 与 Android SDK（compileSdk 34，build-tools 35.0.0；AGP 8.13 强制要求 35）。

```bash
cp local.properties.example local.properties
# 在 local.properties 中配置 sdk.dir
./gradlew :app:assembleRelease
```

构建产物位于 `app/build/outputs/apk/release/`。签名配置为可选项，且**仓库不包含私钥，也不包含任何默认口令**：未放置 `app/keystore/release.jks`、或未设置 `AIDETECTOR_STORE_PASSWORD` 时，回退为 Android 默认调试签名（可安装，但无法覆盖已发布版本）。若需与已发布版本使用相同签名以实现覆盖安装，请自行准备密钥文件，并设置环境变量 `AIDETECTOR_STORE_PASSWORD`、`AIDETECTOR_KEY_ALIAS` 与 `AIDETECTOR_KEY_PASSWORD`。

### 准备模型

APK 不内置任何权重。首次启动后进入「模型」页面，全部 26 个模型均可在此下载：

- **Hugging Face（15 项）**：9 个公开 ONNX 检测器与 Mesmer 的 6 个组件（PE-L 8bit、PE-G 四段、线性头，合计约 1.62 GB）。
  - 每个文件同时登记镜像站 `url`（`hf-mirror.com`）与主站 `urlHf`（`huggingface.co`）；镜像失败（超时 / 5xx / 校验失败）自动切换主站重试，两条链路共用断点文件。
- **GitHub 模型资产（11 项）**：自行转换的 ONNX 模型，存放于本仓库 `models` Release 资产中，无 HF 主站链路。
- **Mesmer 专项**：需下载其 6 个组件后方可执行统一推理。

清单字段示例（`app/src/main/assets/manifest.json`）：

```json
{
  "id": "openfake_swinv2",
  "file": "openfake_swinv2.onnx",
  "url":   "https://github.com/<owner>/<repo>/releases/download/models/openfake_swinv2.onnx",
  "urlHf": "",
  "bytes": 366512681,
  "sha256": "8f739847...cec06",
  "flip": false,
  "vote": true
}
```

各模型的下载地址、文件大小与 SHA-256 均记录于 `app/src/main/assets/manifest.json`。

### 执行检测

依次选择图像、检测模式并启动检测。结果页面展示判定结论、置信档位、各模型分数、取证特征以及局部热点框。

---

## 检测模式

- **极速筛查**：openfake 与 DINOv2 联合，用于快速判断方向。
- **标准检测**：以 openfake 为主判据，结合 DINOv2 与多个同向佐证，输出六类标签，为默认模式（不加载 1.6 GB 的 Mesmer）。
- **精细分析**：在标准检测基础上增加 openfake 分块热点与局部证据。
- **纯生成专项**：五个生成检测器联合，NYUAD 三类输出给出 DALL·E / SD 方向的生成器归因。
- **编辑取证**：以 TruFor 的 `det`（sigmoid）为判据，异常图 `softmax(pred)[1]` 生成定位框；另输出 `conf` 置信度与 Noiseprint++ 噪声指纹作为取证证据。
- **人脸专项**：双深伪模型整图判断，AI 阈值为 0.75。
- **Mesmer 专项**：双骨干五视图融合，含局部热点分析；约需 1.6 GB 模型，耗时较长。
- **场景专项**：新闻/摄影与 SDXL 场景模型，输出参考性结论。
- **细节取证**：高分辨率与纹理模型，辅以 NPR 重采样证据。
- **经典模型组**：六个经典 CNN/CLIP 模型与 umm 反向对照，采用中位数融合。
- **单模型对比**：对勾选模型逐一推理，不输出综合结论。
- **自定义组合**：由用户指定模型组合，须至少包含一个主判据。

---

## 模型清单

完整字段见 `app/src/main/assets/manifest.json`。当前清单共 28 条记录 = 26 个可下载模型 + 1 个逻辑组合项（mesmer）+ 1 个已退役项（smogy_swinb），按来源分类如下。

**Hugging Face 镜像站下载（15 项）**：mirage_siglip2、lpx_swinv2、capcheck_vitb、deepfake_v2、community_vits384、distilled_vits、ai_vs_df_vs_real、resnet50、convnext_t，以及 Mesmer 六组件（mesmer_pel、mesmer_peg_a/b/c/d、mesmer_head）。

**GitHub 模型资产下载（11 项）**：openfake_swinv2、dinov2_deepfake、nyuad_vitb、nahrawy_swint、npr、trufor、sdxl_detector、ateeqq_siglip、umm_vitb、prithiv_siglip2、univfd。

**逻辑组合项（1 项）**：mesmer，代表由六个组件构成的完整模型，供判定引擎与模式配置引用。

**已退役项（1 项）**：smogy_swinb，已由 Mesmer 替代；本地文件存在时仍显示以供删除，删除后不再出现。

> 各模型适用的许可证不同，包括 Apache-2.0、MIT、CC-BY-NC-4.0、CC-BY-NC-SA-4.0、CC-BY-ND-4.0 及若干研究用途限制。商业使用前请逐项核对 `THIRD_PARTY_NOTICES.md` 与原始仓库声明。

---

## 判定逻辑

判定逻辑实现于 `DecisionEngine.kt` 及各专项决策函数，主要规则如下：

- 主判据 openfake 达到 0.5 时判定为 AI 方向；达到 0.85 且至少有一个同向佐证时进入高置信档。主判据缺失时降级至 LPX，并下调置信档位。
- 推理失败的模型输出不参与判定，避免将失败结果误判为「未发现 AI 痕迹」。
- Mesmer 作为佐证时采用 0.9 阈值，其展示分 0.5 对应不确定线，以避免误计同向。
- Mesmer 的三档判定阈值取自官方 `policy.json`；局部热点为实验性功能，不影响整图结论。
- TruFor 的 `det` 输出用于判定，`loc` 输出用于定位，二者来自同一次推理。

---

### 六类输出的判据

| 分类 | 判据 |
|---|---|
| 完全生成 | 主判据 ≥0.80 且重采样痕迹低；或分块 75% 以上 ≥0.5 且中位数 ≥0.55 |
| AI 局部重绘 | 少数窗口明显偏高（高分组 5%–70%、最高 ≥0.70、集中度 ≥0.30）；或 Mesmer 五视图 logit 极差 ≥1.2 且主判据在 0.30–0.92 |
| AI 编辑 | 主判据中高分 + 重采样/拼接痕迹（NPR ≥0.55、TruFor det ≥0.60、或噪声与块效应同时偏高） |
| 混合 | 分块双峰（高分组约占一半、最高 ≥0.75）+ 编辑痕迹；或整图生成 + 编辑痕迹 |
| 未发现痕迹 | 主判据 ≤0.15、佐证 ≤0.45、DINOv2 ≤0.40 |
| 类型未定 | 其余 |

> 局部重绘的分块判据只看分数分布，不要求整图分数低；Mesmer 视图分歧分支额外要求主判据在 0.30–0.92，避免整图确定时误判。

### TruFor 的四路输出

官方 `forward` 返回 `(pred, conf, det, npp)`（源码中的变量名为 `out, conf, det, modal_x`，`npp` 即 `modal_x` 导出后的张量）：

| 索引 | 张量 | 形状 | 用途 |
|---|---|---|---|
| 0 | pred | `[1,2,H,W]` | `softmax(dim=1)[1]` → 异常图，驱动定位框 |
| 1 | conf | `[1,1,H,W]` | 逐像素置信度（sigmoid 均值作为「模型置信度」证据） |
| 2 | det | `[1,1]` | `sigmoid` → 整图篡改分 |
| 3 | npp | `[1,3,H,W]` | Noiseprint++ 指纹（通道 0，能量/峰值统计） |

解码按形状分派，不依赖导出顺序。框的阈值为绝对下限与峰值比例的较大者 `max(0.35, 0.55×峰值)`；只用峰值比例会在真实照片上必然产出一个框。

## 目录结构

```
app/src/main/java/com/aidetector/offline/
  core/     判定引擎（DecisionEngine/Classifier/Consensus）、ONNX 运行时、图像管线
            （ImagePipeline/Resampler/Fusion/Fp16）、Mesmer 引擎、TruFor 解码、
            元数据声明（Metadata）、取证特征、下载与安装
  data/     历史记录、ViewModel
  ui/       Compose 主题
  MainActivity.kt
app/src/main/assets/    manifest.json / fusion.json / policy.json
docs/                   历史阶段报告、模型检索与评测记录、融合实验记录
app/src/test/           判定逻辑单元测试
```

`docs/` 目录收录项目推进过程中形成的历史报告，反映各阶段当时的状态，不代表当前实现。当前实现以本文件、`CHANGELOG.md` 及 `app/src/main/assets/manifest.json` 为准。

---

## 验证

执行 `./gradlew :app:testReleaseUnitTest` 可运行 **61 项**单元测试，覆盖：

- 判定层：失败主判据不误判、强主判据单佐证高置信、LPX 降级。
- 六分类：整图全 AI 不误判局部重绘、NPR 缺失仍可判完全生成、双峰混合。
- 组合共识：反向模型翻转、无信息模型剔除、单模型不夸大置信。
- TruFor：四路输出按形状解码、conf 均值、Noiseprint++ 统计、定位框绝对阈值。
- 重采样与融合：Pillow 同款核、rank-normalise、fp16 舍入、热力图网格与官方一致。
- 边界回归：npp 网格越界、元数据未知文件大小、下载双源候选。

输入输出契约的校验范围：`convnext_t`、`resnet50` 与 Mesmer 的 PE-L 已用 onnxruntime 跑过真实权重并逐项对照；11 个自行转换的模型（openfake、DINOv2、LPX、TruFor 等）因上游未公开 ONNX 权重，仅按官方代码核对了输入尺寸、归一化与输出分派，**未做真实权重推理**。Mesmer 的 fp16 舍入与 numpy 逐位一致，端到端推理链已用真实 PE-L 权重验证。详细证据见 `docs/` 与 `CHANGELOG.md`。

---

## 历史版本

已发布的 APK 位于 [Releases](https://github.com/nfghbxfg/AIImageDetector-Offline/releases)：

- **v2.1.1**（当前推荐）：本仓库内容整体复核后的修订版，修正 Mesmer 会话释放竞态、下载错误聚合与签名口令处理。
- **v2.1.0**：HF 镜像 + 主站双链路下载，补齐英文文档。
- **v2.0.0**：判定链、Mesmer 热力图与 TruFor 输出语义对齐官方实现。
- **v1.9.2 / v1.9.1**：官方功能补全与回归修复（自 v1.9 拉出的历史分支，保留导入制清单）。
- **v1.9**：全下载版，11 个自行转换模型改为 GitHub Release 资产直接下载，不再需要手动导入。
- **v1.8**：画框版，热点区域在图中标注，热点计算改为异步，启用 TruFor 定位图。
- **v1.1**：纯下载版空壳 APK，约 70 MB。
- **v1.0**：完整内置版，约 1.6 GB；因体积较大未上传至 Releases，可由源码自行构建。
- **v1.2 至 v1.7**：中间修复与优化版本，未保留独立 APK；变更内容见 `CHANGELOG.md`。

**签名与覆盖安装**：v1.9 起的发布 APK 均由本项目密钥（`CN=AI Detector`）签名，包名统一为 `com.aidetector.offline`，versionCode 递增，可直接覆盖安装。v1.8 及更早的 APK 由早期构建产生，**签名未经本轮核验**；如遇签名冲突，请先卸载旧版。

---

## 版本历史

| 版本 | 要点 | 变更 |
|---|---|---|
| v2.1.1 | 整体复核：Mesmer 释放竞态、下载错误聚合、签名口令不再内置；文档校正 | [CHANGELOG](CHANGELOG.md) |
| v2.1.0 | HF 镜像 + 主站双链路下载；文档与英文版 | [CHANGELOG](CHANGELOG.md) |
| v2.0.0 | 判定链 / Mesmer 热力图 / TruFor 输出语义对齐官方；六分类重构；组合共识去偏 | [Release](https://github.com/nfghbxfg/AIImageDetector-Offline/releases/tag/v2.0.0) |
| v1.9.2 | 回归修复：npp 网格越界、元数据未知尺寸失效、证据跨模式残留 | [Release](https://github.com/nfghbxfg/AIImageDetector-Offline/releases/tag/v1.9.2) |
| v1.9.1 | 官方功能补全：TruFor conf / Noiseprint++、C2PA/IPTC 元数据、生成器归因 | [Release](https://github.com/nfghbxfg/AIImageDetector-Offline/releases/tag/v1.9.1) |
| v1.9 | 全部模型改为应用内下载 | [Release](https://github.com/nfghbxfg/AIImageDetector-Offline/releases/tag/v1.9) |
| v1.8 | 局部热点画框、Mesmer 异步、TruFor 定位 | [Release](https://github.com/nfghbxfg/AIImageDetector-Offline/releases/tag/v1.8) |
| v1.1 | 纯下载版空壳 APK | [Release](https://github.com/nfghbxfg/AIImageDetector-Offline/releases/tag/v1.1) |

各版本的源码快照可通过对应 tag 检出（`git checkout v2.0.0`）；APK 见 Releases 资产。

## 与官方实现的数值对齐

- Mesmer 的 5 个视图（BICUBIC/LANCZOS + native crops）与官方 `inference.py` 逐像素差 ≤2 色阶；过真实 PE-L 权重后 5 视图 logit 差 ≤0.017（官方容差 0.2）。
- `rank_normalise` 与 `display_p` 与 numpy 参考实现逐值一致；PE-G 头的 fp16 舍入与 numpy 逐位一致（3511 例）。
- 预处理与 PIL 独立实现的分数差 mean 0.0004 / max 0.0064（27 图 × 2 模型）。
- 组合共识权重 `(max(AUC,1-AUC)-0.5)×4`；单有效模型时需加权中心分 ≥0.82 才给结论。

## 许可证

项目源码采用 Apache License 2.0（见 `LICENSE`）。第三方模型与依赖库分别适用各自的许可证，见 `THIRD_PARTY_NOTICES.md`；模型权重版权归各自作者所有。Mesmer 采用 CC-BY-NC-SA-4.0（非商业、相同方式共享），使用前须遵守其约束。

---

## 致谢

感谢 ONNX Runtime、Hugging Face 社区以及各模型作者，包括 OpenFake、DINOv2、TruFor 与 Mesmer 等的贡献。
