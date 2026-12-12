# 变更日志

## v1.9.2（回归修复版）

对 v1.9.1 新增功能做回归，修复 3 个真实缺陷（含 1 个崩溃级）：

- `TruFor.nppStats` 网格越界：段宽由 `w/16` 改为 `ceil(w/16)` 并加索引保护（500×500、20×20 等尺寸此前抛 `ArrayIndexOutOfBoundsException`）。
- `Metadata.scanStream` 未知文件大小时静默失效：`totalSize<=0` 改为按头部窗口扫描。
- TruFor 证据跨模式残留：新增 `resetTrufor()`，`run()` 解析前清空。
- 一致性：`Consensus.orient()` 只翻转 AI 方向分、保留多类 `probs`；元数据命中不再受 6 条上限截断。
- 新增 `FeatureRegressionTest` 9 项，单元测试 47 → 56 项。versionCode 13 / versionName 1.9.2。


## v1.9.1（官方功能补全版）

对齐官方仓库，补齐各模型已提供但此前未消费的输出（共 5 项可实现缺口）：

- **TruFor**：`decode` 按形状识别四路输出；新增 `conf`（置信度均值）与 `np++`（Noiseprint++ 能量/峰值/峰值坐标）取证证据。
- **Mesmer**：新增 `Metadata` 模块，检测 C2PA/JUMBF、IPTC `DigitalSourceType`、XMP `GenerativeAI` 与生成器署名，作为信息性证据（不参与判定）；热点证据补 `frac_likely_ai`。
- **NYUAD**：三类输出（dalle/real/sd）的 DALL·E / SD 分量作为「生成器归因」证据。
- **人脸专项**：`ai_vs_df_vs_real` 的 p(Deepfake) 单独展示。
- 不可实现项：Mesmer 的 `anchor_logit`（权重不在 ONNX 导出中）。

单元测试 36 → 47 项。versionCode 12 / versionName 1.9.1。


## v1.9（全下载版）
- 11 个自行转换 ONNX 上传至 GitHub Release `models` 资产，manifest 改为 http 直链
- 所有 26 个模型均可在应用内下载，不再需要手动导入模型包
- 模型页文案与版本更新（versionCode 11）

## v1.8（画框版）
- 局部热点以纯色边框画在图片上：Mesmer 红框、TruFor 青框
- Mesmer 热点改为异步计算，先出结论再补画框，避免几十秒同步等待计入总时长
- 启用 TruFor 的 `loc` 像素级定位图（此前只用了 `det`），零额外推理生成定位框
- 热点窗口数收敛到 16 以内以控制耗时

## v1.7（热点版）
- 整理各模式判定规则：极速回退改用轻量 nyuad；Mesmer 佐证阈值改为 0.9
- 新增 Mesmer 官方实验性局部热点图（336 滑窗、16–64 窗口）
- 精细分析的分块热点落为可见证据

## v1.6（性能优化版）
- 算子线程数按设备核数动态配置
- PE-G 的 b/c/d 三段并行推理
- 并行加载 ONNX 会话 + 会话保留，连续检测免重复加载
- 张量展平去掉装箱开销

## v1.5.1（修复版）
- 修复 Mesmer 融合键名错误导致的 `No value for mesmer_pel`
- 修复视图生成 RGB/BGR 通道顺序颠倒
- 推理后释放约 1.6 GB 会话

## v1.5（Mesmer 版）
- 确认 Mesmer 强于 Smaug，替换 SMOGY
- 新增 Mesmer 专项模式；SMOGY 软下线（删除前显示、删除后消失）

## v1.4
- 人脸阈值提高到 0.75，主判据权重上调
- 新增场景 / 细节 / 经典三个模式，覆盖全部 21 个模型

## v1.3
- 修复选图必然报「无法读取图片」的回归

## v1.2
- 系统性 bug 审查与修复：失败模型不参与判定、原子导入、会话淘汰、历史原子写盘等

## v1.1（纯下载版）
- APK 不再内置模型，改为应用内下载 + 独立模型包导入
- 补齐 5 个由 PyTorch 转换的 ONNX 模型
