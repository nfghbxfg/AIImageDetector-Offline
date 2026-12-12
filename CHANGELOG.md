# 变更日志

## v2.1.1（全仓库复核版）

对仓库内容做整体复核，修正 3 处代码缺陷与全部文档偏差。

### 修复

- **Mesmer 会话释放竞态**：`releaseAll()` 未与 `predict()` / `heatmap()` 互斥。异步热点仍在 `session.run` 时切换到其他模式，会关闭正在使用的 ONNX 会话，存在原生崩溃风险。释放逻辑改为同锁互斥。
- **下载错误聚合**：`lastErrorSources` 是 object 级全局字段，并发下载多个模型时互相覆盖，与「列出每个源的错误」的承诺不符。改为在抛出的异常消息内逐源累积，删除全局状态。
- **签名口令**：构建脚本为 `storePassword` / `keyPassword` 提供了硬编码默认值。改为只从环境变量读取，缺失时回退 debug 签名；仓库不再含任何口令。

### 文档校正

- README：删除「v1.9 为当前推荐」的过时表述；修正「所有已发布 APK 同一签名」（v1.8 及更早未经核验）；修正「输入输出契约已逐一校验」（仅 3 个模型有真实权重，11 个自制模型未做真实推理）；补六类判据表与 TruFor 四路输出表；说明 28 条 = 26 可下载 + 1 逻辑 + 1 退役。
- 使用说明：单模型结论阈值 0.80 → 0.82；六类规则标注 v1.9 → v2.0.0；TruFor `npp` 由「本 App 不用」改为已用于噪声指纹证据；模型总体积 6.3 GB/预留 13 GB → 8.1 GB/预留 16 GB；补 `modal_x` 与 `npp` 的同义说明。
- USAGE_EN / README_EN：同步上述修正。
- docs/README：删除「已通过真机测试」的不实表述（实际仅做过下载链路端到端校验，UI 未真机点检）。
- CHANGELOG：补记 v1.9.1、v1.9.2 两个历史分支。

版本号 versionCode 22 / versionName 2.1.1。


## v2.1.0（双链路下载版）

- 模型清单为 15 个来自 Hugging Face 的模型同时登记镜像直链 `url`（`hf-mirror.com`）与主站直链 `urlHf`（`huggingface.co`）。
- 下载器改为按源逐个尝试：镜像失败（超时 / 5xx / 大小或 SHA-256 不符）后自动切换主站，两条链路共用 `.part` 断点文件，可在新源上续传。
- 失败提示聚合各源的错误信息，便于区分网络问题与文件问题。
- 新增 `DownloadSourcesTest`（5 项），单元测试总数 56 → 61。
- 文档更新：README 增加双链路说明、清单字段示例与版本历史表；新增英文版 `README_EN.md`、`USAGE_EN.md`；`使用说明.md` 增加版本历史与主站说明。
- 版本号 versionCode 21 / versionName 2.1.0。

## v2.0.0（官方对齐版）

本版以 v1.9 的「全下载」能力为基线，重做判定链与热点图，逐模型对齐官方实现。

### 修复（会导致结论错误的问题）

- **TruFor 输出语义**：官方 `forward` 顺序为 `pred, conf, det, npp`，旧实现把 `pred` 当 `det`、`conf` 当定位图，导致编辑取证分数恒为 0/1、定位框画在置信度图上。改为按形状解码：`det=sigmoid(标量)`、异常图 `softmax(pred,dim=1)[1]`。
- **Mesmer 热点图**：网格改为官方 `grid()` 的均匀铺满算法；坐标基准由 `capped` 改为 `upscaleShort` 后的 `base`；只把越过单窗口 AI 线的窗口画红框（旧版全量画框，真实照片满屏红框）。
- **Mesmer 就绪判断**：`isReady()` 旧实现新建了未加载的注册表，恒为 false。
- **Mesmer 缩放核**：视图与 cap 改为 Pillow 同款 BICUBIC / LANCZOS3（旧版双线性，分数有 0.02–0.1 偏移）。
- **六分类**：`混合` 此前从未产出；`完全生成` 强依赖可选模型 NPR；局部重绘的 z-score 判据会把整图全 AI 误判为局部重绘。改为「编辑痕迹 × 局部/弥漫/双峰」判据。
- **组合共识**：5 个反向模型（capcheck/community/ateeqq/univfd/umm）统一 `1-p` 归一化；AUC≈0.5 与恒定高分模型（resnet50/prithiv/distilled/ai_vs_df）只展示不投票；改为 AUC 加权，单有效模型需 ≥0.82。
- **nppStats 网格越界**：500×500 / 20×20 等非 16 整除尺寸会抛 `ArrayIndexOutOfBoundsException`，段宽改为 `ceil(w/16)`。
- **元数据扫描静默失效**：`totalSize<=0`（部分 provider 返回 -1）时读出 0 字节，改为按头部窗口扫描。
- **TruFor 证据跨模式残留**：`resetTrufor()` + `run()` 解析前清空。
- **预处理**：`shortest_center_crop` 由 Skia 双线性改为 Pillow 同款 BICUBIC，与 PIL 独立实现的分数差由 mean 0.044/max 0.61 降到 mean 0.0004/max 0.0064。

### 新增

- TruFor `conf`（模型置信度）与 `np++`（Noiseprint++ 噪声指纹：能量均值/峰值/峰值坐标）取证证据。
- `Metadata` 模块：C2PA/JUMBF、IPTC DigitalSourceType、XMP GenerativeAI、生成器署名（Midjourney/SD/ComfyUI/Firefly/DALL·E/FLUX）检测；信息性证据，不参与判定。
- NYUAD 三类输出的生成器归因（DALL·E / SD 分量）；人脸专项 p(Deepfake) 分量。
- Mesmer 热点证据补 `frac_likely_ai`。
- 单元测试 36 → 56 项（判定/六分类/共识/TruFor/重采样/热力图网格/官方功能/边界回归）。

### 性能与工程

- 标准检测不再加载 1.6 GB 的 Mesmer（约 10s → 2–4s），需要时使用「Mesmer 专项」。
- 分块上限 36、热力图窗口上限 32；模型会话按 1.5× 文件大小计内存预算；Mesmer 常驻时从预算扣除。
- 版本号 versionCode 20 / versionName 2.0.0；移除被 AGP 8.13 忽略的 `buildToolsVersion 34`。


## v1.9.2（回归修复版，历史分支）

自 v1.9 拉出的快照分支，用于保留官方功能补全后的回归修复记录。

- `TruFor.nppStats` 网格越界：段宽由 `w/16` 改为 `ceil(w/16)` 并加索引保护（500×500、20×20 等尺寸抛 `ArrayIndexOutOfBoundsException`）。
- `Metadata.scanStream` 未知文件大小时静默失效：`totalSize<=0` 改为按头部窗口扫描。
- TruFor 证据跨模式残留：新增 `resetTrufor()`，`run()` 解析前清空。
- 一致性：`Consensus.orient()` 只翻转 AI 方向分、保留多类 `probs`；元数据命中不再受 6 条上限截断。
- 单元测试 47 → 56 项。versionCode 13 / versionName 1.9.2。

## v1.9.1（官方功能补全版，历史分支）

自 v1.9 拉出的快照分支，补齐各模型已提供但此前未消费的输出（5 项可实现缺口）。

- **TruFor**：`decode` 按形状识别 `pred/conf/det/npp`；新增 `conf`（置信度均值）与 `np++`（Noiseprint++ 能量/峰值/峰值坐标）取证证据。
- **Metadata**（新增）：C2PA/JUMBF、IPTC `DigitalSourceType`、XMP `GenerativeAI` 与生成器署名检测，信息性证据，不参与判定。
- **NYUAD**：三类输出（dalle/real/sd）的 DALL·E / SD 分量作为「生成器归因」证据。
- **人脸专项**：`ai_vs_df_vs_real` 的 p(Deepfake) 单独展示。
- **Mesmer**：热点证据补 `frac_likely_ai`。
- 不可实现项：Mesmer 的 `anchor_logit`（权重不在 ONNX 导出中）。
- 单元测试 36 → 47 项。versionCode 12 / versionName 1.9.1。

## v1.9（全下载版）

- 将 11 个自行转换的 ONNX 模型上传至本仓库 `models` Release 资产，manifest 中的来源由 `import` 调整为 `http` 直链。
- 全部 26 个模型均可在应用内下载，取消了手动导入模型包的必要流程；本地导入保留为网络异常时的兜底方案。
- 更新模型管理页面的来源标识与版本信息（versionCode 11，versionName 1.9）。

## v1.8（画框版）

- 局部热点由文字描述改为在图像上绘制纯色边框：Mesmer 使用红色，TruFor 使用青色。
- Mesmer 热点分析改为异步执行，先输出整图结论，再补充绘制热点框，避免同步等待计入总耗时。
- 启用 TruFor 的 `loc` 像素级定位图，与 `det` 判据共用同一次推理，无额外推理开销。
- 将热点窗口数量上限收敛至 16，以控制分析耗时。

## v1.7（热点版）

- 整理各模式判定规则：极速筛查的回退模型调整为轻量的 nyuad；Mesmer 作为佐证时使用 0.9 阈值。
- 引入 Mesmer 官方实验性局部热点分析，采用 336 像素滑窗，窗口数量范围为 16 至 64。
- 精细分析模式的分块热点结果以可见证据形式呈现。

## v1.6（性能优化版）

- 算子线程数根据设备处理器核心数动态配置。
- PE-G 的 b/c/d 三段支持并行推理。
- ONNX 会话改为并行加载并保留，连续检测无需重复加载模型。
- 张量展平实现去除装箱开销。

## v1.5.1（修复版）

- 修复 Mesmer 融合键名错误导致的 `No value for mesmer_pel` 异常。
- 修复视图生成阶段 RGB 与 BGR 通道顺序颠倒的问题。
- 单次推理完成后释放约 1.6 GB 会话内存。

## v1.5（Mesmer 版）

- 确认 Mesmer 性能优于 Smaug，以 Mesmer 替换 SMOGY。
- 新增 Mesmer 专项模式；SMOGY 进入退役状态，本地文件存在时仍可删除，删除后不再显示。

## v1.4

- 人脸专项的 AI 阈值提高至 0.75，主判据权重相应上调。
- 新增场景专项、细节取证与经典模型组三个模式，使全部 21 个模型均纳入至少一个固定模式。

## v1.3

- 修复选图时必然出现「无法读取图片」错误的回归问题。

## v1.2

- 开展系统性缺陷审查与修复，包括失败模型不参与判定、原子化导入、会话内存淘汰与历史记录原子写盘等。

## v1.1（纯下载版）

- APK 不再内置模型，改为应用内下载与独立模型包导入相结合的方式。
- 补齐 5 个由 PyTorch 权重转换得到的 ONNX 模型。
