# 贡献指南

欢迎提交 Issue 与 Pull Request。

- **Bug 报告**：请附设备型号、Android 版本、模式、复现步骤与截图/报错文字
- **模型增补**：请提供权重直链、许可证、输入输出契约与 SHA-256，并说明评测依据
- **代码改动**：保持 `DecisionEngine` 的「失败不参与判定」与不确定提示语义；新增模型需在 `manifest.json` 登记并纳入至少一个固定模式
- **测试**：`./gradlew :app:testReleaseUnitTest` 应通过

源码许可为 Apache-2.0；贡献即视为同意该许可。请勿提交模型权重、签名私钥或本地 `local.properties`。
