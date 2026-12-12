# 15 · TruFor 落地与 Bombek1 的传输问题

日期：2026-12-06
输入：`TruFor-main.zip`（124 MB，含完整代码与 mit_b2、noiseprint++ 子权重）、`TruFor-Swift-MLX.safetensors`（274,919,068 字节）。
说明：两个文件在资料库里同样是 HTML 外壳，取节点直链后拿到真文件。

---

## 一、TruFor：权重成功加载，但实测无效

### 1.1 加载链路打通了

```
代码        TruFor_train_test/（完整：lib/models/cmx、dataset、test.py）
子权重      pretrained_models/segformers/mit_b2.pth（95 MB）
            pretrained_models/noiseprint++/noiseprint++.th
主权重      trufor_mlx.safetensors → 927 个张量，键名是标准 PyTorch 命名
            （backbone.FFMs.* / dncnn.* / loc_head.* / conf_head.* / det_head.*）
模型        68.7 M 参数，detconfcmx（CMX + SegFormer-B2 + Noiseprint++ 双流）
加载结果    模型 952 键 vs 权重 927 键，缺失的 25 个全是 BatchNorm 的
            num_batches_tracked（推理无关），unexpected 0，strict 加载通过
```

**这一步本身是有价值的**：MLX 仓库的 safetensors 确实能还原成官方 TruFor，不用原版 `trufor.pth.tar`。

### 1.2 但检测结果反向

跑完 60 张（长边限 1280，与官方"不 resize"冲突，但原生分辨率单张 42 s，不可行）：

```
det AUC        0.354   ← 翻转后 0.646，即"真实图比 AI 图更像被篡改"
det 均值        AI 0.209 / 真实 0.331
map_mean AUC   0.565
map_p99 AUC    0.565
耗时            中位数 11.6 s，最长 22.7 s（x86 CPU）
```

按类别（det AUC）：

```
强修人像     4 张   0.632   ← 唯一过 0.6
混合截屏     4 张   0.500
元宝          4 张   0.368
AI 编辑      10 张  0.365
相机优化     13 张   0.330   ← 反
动漫          4 张   0.191
SD 写实       3 张   0.157
多轮处理      1 张   0.059
```

### 1.3 mask 在真实照片上大面积误报

这是决定性的证据。一张真实风景照（山与天空）：

```
det 0.239，map mean 0.292，max 0.992
```

热力图上，山体与植被的边界被整片标成高异常（红色），覆盖面积超过画面 40%。这不是"定位到了一个可疑点"，是"把自然纹理当成了篡改"。

叠加图见 `trufor_vis_0.png`、`trufor_vis_1.png`。

### 1.4 为什么

三个原因叠加：

1. **训练目标不对**。TruFor 训练在 CASIA v2、IMD2020、FantasticReality、COCO 拼接集上，学的是"拼接边界、修补痕迹"，不是"AI 生成指纹"。你的测试集里没有传统拼接图，它的强项用不上。
2. **resize 破坏了 Noiseprint++**。官方明确要求"不 resize"，但原生分辨率 1152×2048 单张 42.8 s，端上要 2 分钟以上，不 resize 就没有可用性。限到 1280 后，重采样本身就在制造它要找的"痕迹"。
3. **高分辨率自然纹理**是它的已知弱点。真实风景的树、草、山脊线在噪声域上就是不连续的，与拼接边界在特征空间里难以区分。

### 1.5 结论

**排除。** 不进方案、不进 manifest。

保留代码与权重在 `models/trufor/`，原因有二：一是"官方 mask 模型到底行不行"这个问题已经有了实测答案，避免以后重复；二是如果将来拿到"传统拼接/PS 合成"的测试集，它可能有效。

---

## 二、Bombek1：文件太大，需要换传输方式

### 2.1 它的结构（从 model.py + config.json 读出）

```
backbone_siglip   google/siglip2-so400m-patch14-384   1152 维
backbone_dinov2   vit_large_patch14_dinov2.lvd142m    1024 维
LoRA              rank 32, alpha 64, 目标层 q_proj/v_proj
输入              392×392
融合              2176 维 → LayerNorm → Linear(512) → 分类
```

2 GB 的 .pt 是自包含的（两个 backbone 的权重都在里面），这一点很好——转换时不需要再从 HF 拉 backbone。

### 2.2 "软件内导入"能做到，但导入的不是 .pt

你要的"到时候导入进去"，产品上完全可行，我已经把它写进方案（见第三节）。但有一个硬限制：

**Android 不能直接加载 `.pt`。** `.pt` 是 Python pickle，里面还引用了 `model.py` 里定义的 `EnsembleAIDetector`、`LoRALinear` 这些自定义类，端上没有 Python 解释器，也没有这些类。

所以导入的必须是**转换产物**：ONNX（主运行时）或 `.pte`（ExecuTorch 备胎）。转换只能在开发期做一次，产物大约：

```
FP32 ONNX   ~2.0 GB
FP16 ONNX   ~1.0 GB
```

端上峰值内存估计 3.5–4.5 GB，能过 6 GB 门槛，但只能放精细模式，且低端机跑不动。

### 2.3 我需要你做的事（三选一）

**A. 分卷上传（最省事）**

用 7z 把 `pytorch_model.pt` 切成 4 卷，每卷 500 MB：

```
7z a -v500m bombek.7z pytorch_model.pt
→ bombek.7z.001 ~ bombek.7z.004
```

四卷 + `model.py` + `config.json` 一起传资料库。我这边合并解压。

**B. 网盘直链**

传到百度网盘/阿里云盘/夸克，给我分享链接（带提取码）。只要我能下就行，2 GB 我用后台任务拉。

**C. 排除，用替代**

如果 A、B 都麻烦，我建议排除 Bombek1，改用下面两个更轻的（都是 300 MB 级）：

```
bendavidsteel/openfake-swinv2-base   331.5 MB   OpenFake 2025 新分布
Timouse/ai_vs_real_upscaled_image    327.3 MB   放大图专项
```

它们的"退化鲁棒"没有 Bombek1 那么明确（Bombek1 是 JPEG 30–95 + 模糊 + 噪声 + 缩放四类增强），但体积小 6 倍，端上能常驻。

---

## 三、应用内模型导入：设计（这条对以后所有大模型都有用）

既然 Bombek1 是 2 GB、UnivFD 是 1.16 GB，靠打包和下载都不现实。方案里加一个功能：

```
设置 → 模型管理 → 导入本地模型
  │
  ├─ 选择文件（SAF，支持 .onnx / .pte）
  ├─ 读取内置清单匹配（按文件名 + 大小）
  │    ├─ 命中：校验 SHA-256 → 通过则登记为"已导入"
  │    └─ 未命中：拒绝，并提示"该模型不在支持列表"
  ├─ 迁移到应用私有目录（避免 SAF 权限失效）
  ├─ 写入 local manifest（source=imported, path, sha256, imported_at）
  └─ 立即可用于检测（与下载的模型同等对待）
```

三条规则：

1. **只接受清单内的模型**。不做"任意 ONNX 都能跑"——输入尺寸、归一化、类别索引任何一个不对，结果就是错的，而用户看不出来。
2. **导入后仍校验 SHA-256**。防止文件损坏或版本不符。
3. **导入的模型不参与自动更新**。用户手动替换才更新。

这个功能同时解决了 Bombek1、UnivFD 这类大模型的部署问题，也符合你"软件内导入"的想法。

---

## 四、本轮小结

```
模型            结果
Tamarillo       排除    AUC 0.428，把 SD 写实图判成 human
TruFor          排除    det AUC 0.354，真实风景照 mask 大面积误报，11.6 s/张
AEROBLADE       保留    作为取证证据维度（相机优化子集 AUC 0.719，与 LPX 相关 0.155）
Bombek1         待定    需要分卷或网盘，2 GB 无法直接传
```

模型池仍是 **18 个**。AEROBLADE 以"证据维度"身份进入方案，不计入分类器数量。

到目前为止，从外部补充的 4 个模型里，2 个无效、1 个部分有效、1 个卡在传输。**这不是坏消息——它说明"模型卡上写的指标"和"在你的数据上的表现"是两回事**，而这正是这个项目一开始就要解决的问题。
