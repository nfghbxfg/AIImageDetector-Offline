# 08 · 关于 ExecuTorch 的判定与运行时选型

> 你收集的六条信息，**五条正确、一条推论错误**。错误的那条恰好是结论所依赖的前提：**不存在「原生格式推理」这条路**——ExecuTorch 不加载 `.pth`，它加载的是 `torch.export` 编译出来的 `.pte`。所以「如果正确就用原生格式推理」这个分支在物理上无法执行；真实的选择是「转换到哪个终点」，不是「转不转」。
>
> 本轮我还把 NPR 真的导成了 `.pte` 并跑通，用实测数据替代「理论兼容」这四个字。

---

## 一、逐条判定

### 1. 「ExecuTorch：无需转 ONNX/TFLite；torch.export() → .pte → Android/iOS 加载推理；可针对 CPU/GPU/NPU 优化」——**正确**

补三处精确化：

- 完整链路是 `torch.export()` 得到 `ExportedProgram` → 降到 Edge Dialect（ATen 算子集）→ `to_executorch()` 序列化成 **flatbuffer 格式的 `.pte`** → Android 侧用 `executorch.aar` 里的 `Module.load()` 加载。
- Android 可用后端只有四类：**XNNPACK（CPU，默认）、Vulkan（GPU）、Qualcomm QNN（NPU）、MediaTek NeuroPilot（NPU）**。**没有通用 NNAPI 后端**——所谓「NPU 优化」是按芯片厂商各做一套，不是一份产物通吃。
- 非 XNNPACK 后端的算子覆盖不完整，碰到不支持的算子会退回逐算子 CPU 执行，加速基本归零（ExecuTorch 论文明确写了这一点）。

### 2. 「无需转 ONNX/TFLite」——**字面正确，但由此推出「原生格式推理」是错的**

`.pte` 不是 `.pth`。它是 AOT 编译产物，和 `.onnx`、`.tflite` 是同一层级的东西——都是一种**新的模型格式**。区别只在于：ONNX 要经过一次算子映射（PyTorch op → ONNX op），ExecuTorch 不需要，因为它直接复用 ATen 语义。

所以准确说法是：**ExecuTorch 省掉的是「算子映射」这一步，不是「格式转换」这一步。** 你的原话「无需转 ONNX」成立，「无需转换」不成立。

### 3. 「PyTorch Mobile：torch.jit.trace → TorchScript → .ptl → 手机端加载」——**正确，但这条路已经死了**

PyTorch 官方文档原文：

> "PyTorch Mobile is no longer actively supported. Please check out ExecuTorch, PyTorch's all-new on-device inference library."

而且 ExecuTorch 论文给了量化对比：同一个最小模型，PyTorch Mobile 解释器单次推理 654,009 CPU cycles，ExecuTorch 9,272 cycles，**差 70.5 倍**；加载阶段差 5.3 倍、初始化差 37.4 倍。

**结论：PyTorch Mobile 不在候选里，连备胎都不该当。**

### 4. 「TruFor/NPR 无官方移动端案例；二者均为 PyTorch 模型，理论兼容 ExecuTorch」——**前半正确，后半我已实测为真**

不是「理论兼容」，是**已经跑通**。NPR 的实测（本机 x86，ExecuTorch 1.6.0）：

- `torch.export.export()` 成功，233 个节点
- XNNPACK 分区成功，10.6 秒
- `.pte` 5,754,244 字节
- 静态 512×512：PyTorch `-10.773265` vs ExecuTorch `-10.773263`，**误差 1.9e-06**
- 动态尺寸（256–2048）：需先去掉模型里的 `if w % 2 == 1` 奇偶守卫，之后 512²、768×1024、640×480 三个尺寸误差均 ≤5e-06
- 速度：1024×1024 单次，ExecuTorch 275ms vs ONNX Runtime 340ms（同机 4 线程，**ET 快约 19%**）

也就是说：**NPR 在 ExecuTorch 上不仅兼容，还略快。** 这条你收集对了。

### 5. 「TruFor 难点：双流输入、Transformer 融合、算子不支持、内存高、动态形状」——**方向正确，但不是当前的卡点**

TruFor 的真实卡点在第 0 步：**权重拿不到**（三条路径全断，见 06 报告）。拿不到权重，讨论它能不能导出没有意义。

而且「双流输入」在 ExecuTorch 里不是问题——`forward(rgb, noise)` 两个 Tensor 入参是标准支持；`torch.export` 支持多输入。「内存高」也不是格式问题，是模型本身 281MB 权重 + SegFormer 激活，换任何运行时都一样。

### 6. 「失败就改模型/加自定义算子，仍在 PyTorch 生态内处理」——**正确，但代价被低估**

ExecuTorch 加自定义算子要：写 C++ kernel → 注册 schema → 重新编译 AAR（要 NDK、要按 ABI 出包）→ Java 层还要能调到。这条链路对个人研究项目是**天级工作量**，而 ONNX 侧遇到不支持算子，通常可以用等价子图改写（拆 op、换插值实现），是**小时级**。

---

## 二、决定性事实：17 个模型里有 10 个只有 ONNX

这条比上面所有技术细节都重要：

- **10 个基线模型**来自 ImageToolbox 的 ONNX 仓库，**没有 PyTorch 源码、没有 state_dict**，只有 `.onnx`。它们**永远不可能**变成 `.pte`。
- 只有我们自己导出的 7 个（6 个 HF 模型 + NPR）有 PyTorch 权重，理论上可以走 ExecuTorch。

所以 ExecuTorch **不可能成为唯一运行时**。采用它就等于在一个 App 里同时背两套原生推理栈：两套 so、两份内存池、两套预处理、两套模型契约、两套错误处理。对「检测全程离线、模型可下载、20 个模型可切换」这种复杂度，这是纯负担。

---

## 三、我的选型结论

**ONNX Runtime 作为唯一运行时；ExecuTorch 作为「ONNX 导不出来时」的备胎，不默认启用。**

理由按权重排序：

1. **覆盖面**：10/17 模型只有 ONNX，ORT 是唯一能统一全部模型的方案；
2. **已验证**：NPR 的 ONNX 数值一致性 3.8e-05（原生分辨率 12 张），ET 是 5e-06，两者对分类结果没有任何影响（logit 差 1e-5，softmax 后差 1e-9 量级）；
3. **收益不足**：ET 在同机快 19%，但这是 x86 桌面 CPU 的数字；Android 上两者都走 XNNPACK，差距会收窄，而代价是多一套运行时；
4. **无痛性存疑**：ET 的动态 shape 需要改模型（NPR 的奇偶守卫必须去掉），说明「不改模型直接导出」并不成立。

**唯一会让我改用 ExecuTorch 的触发条件**（写死在这里，避免以后拍脑袋）：

- TruFor 的 ONNX 导出因算子问题失败，而 `torch.export` 成功 → 为 TruFor 单独接 ET，其余模型仍走 ORT；
- 或者需要在骁龙 8 系 NPU 上跑重量级模型（QNN 后端），且实测加速 ≥2 倍。

除这两种情况，不做双运行时。

---

## 四、需要你确认的一句话

如果你坚持「能走 ExecuTorch 的模型就走 ExecuTorch」，我可以照做，但要接受三个后果：**APK 多一套原生库、内存峰值多一份、以及未来每加一个模型都要判断它属于哪套栈**。我的建议是不这么做。

你要是认可「ONNX 统一 + ET 备胎」，我就按这个继续：先补到 20 个模型，再做融合实验，然后进阶段 3。
