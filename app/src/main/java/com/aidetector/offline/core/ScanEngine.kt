package com.aidetector.offline.core

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

enum class ScanMode(val cn: String, val desc: String) {
    QUICK("极速筛查", "openfake + DINOv2，201ms，判断方向"),
    STANDARD("标准检测", "七模型联合，六类标签，默认"),
    DEEP("精细分析", "加 512 分块，输出局部热点"),
    PURE_GEN("纯生成专项", "五个生成检测器，含生成器归因"),
    EDIT_FORENSIC("编辑取证", "TruFor det 判据 + loc 定位框（需导入）"),
    FACE("人脸专项", "深伪双模型整图判断，AI 阈值 0.75"),
    MESMER("Mesmer 专项", "双骨干五视图融合，强于 Smaug；含局部热点分析（较慢）"),
    SCENE("场景专项", "新闻/摄影与 SDXL 场景模型，参考结论"),
    DETAIL("细节取证", "高分辨率与纹理模型，辅以重采样证据"),
    CLASSIC("经典模型组", "经典 CNN/CLIP 六模型 + 反向对照，较慢"),
    COMPARE("单模型对比", "选中的模型逐一跑，不给综合结论"),
    CUSTOM("自定义组合", "勾选模型，至少含一个主判据"),
}

data class TileScore(val rect: Rect, val score: Float)

/** 图中可疑区域框：rect 为原图坐标，source 决定边框颜色 */
data class HotspotBox(
    val rect: Rect,
    val score: Float,
    val source: String,       // "mesmer" | "trufor"
) {
    val isTrufor get() = source == "trufor"
}

data class ScanResult(
    val mode: ScanMode,
    val decision: Decision,
    val outputs: List<ModelOutput>,
    val tiles: List<TileScore> = emptyList(),
    val hotspot: Float = 0f,
    val totalMs: Long = 0,
    val warnings: List<String> = emptyList(),
    val forensics: List<EvidenceItem> = emptyList(),
    val boxes: List<HotspotBox> = emptyList(),
    /** 热点是否仍在后台计算（Mesmer 异步热点） */
    val boxesPending: Boolean = false,
)

class ScanEngine(
    private val ctx: Context,
    private val registry: ModelRegistry,
    private val ort: OrtEngine,
) {
    private val mesmer by lazy { MesmerEngine(ctx) }

    fun mesmerReady(): Boolean = mesmer.isReady()

    fun releaseMesmer() = mesmer.releaseAll()

    fun modelsFor(mode: ScanMode, custom: List<String> = emptyList()): List<ModelSpec> = when (mode) {
        ScanMode.QUICK -> {
            val core = listOfNotNull(registry.primary(), registry.hardSupport())
                .filter { registry.isReady(it) }
            if (core.isNotEmpty()) core
            else listOfNotNull(registry.get("lpx_swinv2"), registry.get("nyuad_vitb"))
                .filter { registry.isReady(it) }
        }
        ScanMode.STANDARD -> listOfNotNull(registry.primary(), registry.hardSupport()) +
                registry.supports() + listOfNotNull(registry.get("npr"))
        ScanMode.DEEP -> modelsFor(ScanMode.STANDARD) + listOfNotNull(registry.get("aeroblade_vae"))
        ScanMode.PURE_GEN -> listOfNotNull(
            registry.get("openfake_swinv2"), registry.get("lpx_swinv2"),
            registry.get("mesmer"), registry.get("sdxl_detector"), registry.get("nyuad_vitb")
        )
        ScanMode.EDIT_FORENSIC -> listOfNotNull(registry.get("trufor"))
        ScanMode.FACE -> listOfNotNull(registry.get("deepfake_v2"), registry.get("ai_vs_df_vs_real"))
        ScanMode.MESMER -> listOfNotNull(registry.get("mesmer"))
        ScanMode.SCENE -> SCENE_IDS.mapNotNull { registry.get(it) }
        ScanMode.DETAIL -> {
            val detectors = DETAIL_IDS.mapNotNull { registry.get(it) }
            // 只有 NPR 装了时不必空跑，直接走"细节模型未安装"
            if (detectors.any { registry.isReady(it) }) {
                detectors + listOfNotNull(registry.get("npr"))
            } else detectors
        }
        ScanMode.CLASSIC -> CLASSIC_IDS.mapNotNull { registry.get(it) }
        ScanMode.COMPARE, ScanMode.CUSTOM -> custom.mapNotNull { registry.get(it) }
    }

    private val slowModes = setOf(ScanMode.SCENE, ScanMode.DETAIL, ScanMode.CLASSIC)

    suspend fun scan(
        mode: ScanMode,
        bmp: Bitmap,
        customIds: List<String> = emptyList(),
        onStep: (String, Int, Int) -> Unit = { _, _, _ -> },
    ): ScanResult = withContext(Dispatchers.Default) {
        val t0 = System.currentTimeMillis()
        // Mesmer 会话约 1.6GB：进入其他模式前释放；Mesmer 专项连续检测时保留，免重复加载
        if (mode != ScanMode.MESMER) mesmer.releaseAll()
        val warnings = mutableListOf<String>()
        val specs = modelsFor(mode, customIds).filter { registry.isReady(it) }
        if (specs.isEmpty()) {
            val decision = when (mode) {
                ScanMode.EDIT_FORENSIC -> forensicDecision(emptyMap())
                ScanMode.FACE -> faceDecision(emptyMap())
                ScanMode.MESMER -> mesmerDecision(emptyMap())
                ScanMode.SCENE -> sceneDecision(emptyMap())
                ScanMode.DETAIL -> detailDecision(emptyMap())
                ScanMode.CLASSIC -> classicDecision(emptyMap())
                else -> Decision(Verdict.UNCERTAIN, Tier.UNCERTAIN, SubLabel.UNKNOWN,
                    listOf(EvidenceItem("没有可用模型", "该模式所需的模型均未安装。请到「模型」页下载公开模型，或导入自行转换的模型包。", false)),
                    emptyMap(), "无可用模型")
            }
            return@withContext ScanResult(
                mode, decision, emptyList(), totalMs = 0,
                warnings = listOf(decision.headlineDetail)
            )
        }

        val outputs = mutableListOf<ModelOutput>()
        specs.forEachIndexed { i, spec ->
            onStep(spec.name, i + 1, specs.size)
            if (spec.isComposite) {
                // Mesmer：6 组件统一推理，结果映射为 ModelOutput
                val r = mesmer.predict(bmp)
                outputs += ModelOutput(
                    modelId = "mesmer",
                    aiProb = r.aiProb,
                    probs = floatArrayOf(r.aiProb, 1f - r.aiProb),
                    ms = r.ms,
                    error = if (r.ok) null else r.error,
                )
                if (!r.ok) warnings += "Mesmer: ${r.error}"
            } else {
                val cap = if (spec.id == "npr") 1280 else 0
                val out = ort.run(spec, bmp, cap)
                outputs += out
                if (!out.ok) warnings += "${spec.name}: ${out.error}"
                // 这些模式动辄 2GB+ 权重，逐个释放，避免连续加载把内存顶满
                if (mode in slowModes) ort.release(spec.id)
            }
        }

        var tiles = emptyList<TileScore>()
        var hotspot = 0f
        if (mode == ScanMode.DEEP) {
            val primarySpec = registry.primary()
            if (primarySpec != null && registry.isReady(primarySpec) && max(bmp.width, bmp.height) > 1024) {
                val (t, h) = tileScan(bmp, primarySpec)
                tiles = t; hotspot = h
            }
        }

        var forensics = if (mode == ScanMode.DEEP || mode == ScanMode.STANDARD) {
            runCatching { Forensic.describe(Forensic.analyze(bmp)) }.getOrDefault(emptyList())
        } else emptyList()

        // Mesmer 局部热点改为异步（见 mesmerHotspots），避免几十秒同步等待计入总时长
        val boxes = mutableListOf<HotspotBox>()
        if (mode == ScanMode.EDIT_FORENSIC) {
            // TruFor 的 loc 定位图已在推理时顺带提取，按网格聚合为框，零额外推理
            val loc = ort.consumeTruforLoc()
            if (loc != null && loc.size == 512 * 512) {
                boxes += truforBoxes(loc, bmp.width, bmp.height)
            }
        }
        // 精细分析：openfake 分块热点落为可见证据
        if (mode == ScanMode.DEEP && tiles.isNotEmpty()) {
            val w = bmp.width.coerceAtLeast(1); val h = bmp.height.coerceAtLeast(1)
            val top = tiles.sortedByDescending { it.score }.take(3)
            forensics = forensics + EvidenceItem(
                "局部热点（openfake 分块）",
                top.joinToString("；") { t ->
                    val cx = (t.rect.left + t.rect.right) / 2f / w
                    val cy = (t.rect.top + t.rect.bottom) / 2f / h
                    "${regionName(cx, cy)} 分 ${"%.2f".format(t.score)}"
                },
                hotspot >= 0.5f
            )
        }

        val supportIds = registry.supports().map { it.id }
        val byId = outputs.associateBy { it.modelId }
        val decision = when (mode) {
            ScanMode.EDIT_FORENSIC -> forensicDecision(byId)
            ScanMode.FACE -> faceDecision(byId)
            ScanMode.MESMER -> mesmerDecision(byId)
            ScanMode.SCENE -> sceneDecision(byId)
            ScanMode.DETAIL -> detailDecision(byId)
            ScanMode.CLASSIC -> classicDecision(byId)
            else -> DecisionEngine.decide(byId, supportIds, hotspot)
        }

        ScanResult(
            mode = mode,
            decision = decision,
            outputs = outputs,
            tiles = tiles,
            hotspot = hotspot,
            totalMs = System.currentTimeMillis() - t0,
            warnings = warnings,
            forensics = forensics,
            boxes = boxes,
            boxesPending = mode == ScanMode.MESMER && outputs.any { it.ok },
        )
    }

    /**
     * 后台计算 Mesmer 局部热点（不阻塞主结论）。
     * 返回框与证据；窗口数已在引擎内收敛到 16 以内以控制耗时。
     */
    suspend fun mesmerHotspots(bmp: Bitmap): Pair<List<HotspotBox>, List<EvidenceItem>> =
        withContext(Dispatchers.Default) {
            val hm = mesmer.heatmap(bmp)
            hm.tiles.map { HotspotBox(it.rect, it.score, "mesmer") } to hm.evidence
        }

    /** TruFor loc [1,1,512,512] -> 16x16 网格取显著块，映射回原图坐标 */
    private fun truforBoxes(loc: FloatArray, iw: Int, ih: Int): List<HotspotBox> {
        val N = 16; val cell = 512 / N
        var peak = 0f
        for (v in loc) if (v.isFinite() && v > peak) peak = v
        if (peak <= 1e-6f) return emptyList()
        val th = peak * 0.55f
        val out = mutableListOf<HotspotBox>()
        for (gy in 0 until N) for (gx in 0 until N) {
            var sum = 0f; var n = 0
            for (y in gy * cell until (gy + 1) * cell)
                for (x in gx * cell until (gx + 1) * cell) {
                    sum += loc[y * 512 + x]; n++
                }
            val avg = if (n > 0) sum / n else 0f
            if (avg >= th) {
                val l = gx * iw / 512; val t = gy * ih / 512
                val r = (gx + 1) * iw / 512; val b = (gy + 1) * ih / 512
                out += HotspotBox(Rect(l, t, r, b), avg / peak, "trufor")
            }
        }
        // 最多保留 24 个显著框，按分数降序
        return out.sortedByDescending { it.score }.take(24)
    }

    /** 分块：512 tile / 50% overlap，只跑主判据，返回热点集中度 */
    private fun tileScan(bmp: Bitmap, spec: ModelSpec): Pair<List<TileScore>, Float> {
        val tile = 512
        val step = tile / 2
        val scores = mutableListOf<TileScore>()
        var y = 0
        while (y < bmp.height) {
            var x = 0
            while (x < bmp.width) {
                val w = min(tile, bmp.width - x)
                val h = min(tile, bmp.height - y)
                if (w >= 128 && h >= 128) {
                    val crop = Bitmap.createBitmap(bmp, x, y, w, h)
                    val out = ort.run(spec, crop)
                    if (crop !== bmp) crop.recycle()
                    if (out.ok) scores += TileScore(Rect(x, y, x + w, y + h), out.aiProb)
                }
                x += step
            }
            y += step
        }
        if (scores.size < 3) return scores to 0f
        val arr = scores.map { it.score }.sorted()
        val median = arr[arr.size / 2]
        val mean = arr.average().toFloat()
        val sd = sqrt(arr.sumOf { ((it - mean) * (it - mean)).toDouble() } / arr.size).toFloat() + 1e-6f
        val topN = max(1, (arr.size * 0.1f).roundToInt())
        val topMean = arr.takeLast(topN).average().toFloat()
        val z = (topMean - median) / sd
        val hotspot = (z / 3f).coerceIn(0f, 1f)
        return scores to hotspot
    }

    /** 人脸专项：两个深伪模型直接出结论，不依赖 openfake 主判据 */
    private fun faceDecision(byId: Map<String, ModelOutput>): Decision {
        val a = byId["deepfake_v2"]?.takeIf { it.ok }?.aiProb
        val b = byId["ai_vs_df_vs_real"]?.takeIf { it.ok }?.aiProb
        if (a == null && b == null) {
            return Decision(Verdict.UNCERTAIN, Tier.UNCERTAIN, SubLabel.UNKNOWN,
                listOf(EvidenceItem("模型未安装", "人脸专项需要 deepfake_v2 或 ai_vs_df_vs_real，请到「模型」页下载", false)),
                byId.mapValues { it.value.aiProb }, "人脸模型未就绪")
        }
        val score = listOfNotNull(a, b).average().toFloat()
        // 只有一个模型时视为一致；两个都在但方向相反则判不确定
        val agree = if (a != null && b != null) (a >= 0.5f) == (b >= 0.5f) else true
        val tier = when {
            !agree -> Tier.UNCERTAIN
            score >= 0.85f -> Tier.HIGH
            score >= 0.75f -> Tier.MEDIUM   // 人脸 AI 判定阈值提高到 0.75
            score <= 0.25f -> Tier.LOW
            else -> Tier.UNCERTAIN
        }
        val verdict = when (tier) {
            Tier.HIGH, Tier.MEDIUM -> Verdict.AI
            Tier.LOW -> Verdict.NOT_FOUND
            else -> Verdict.UNCERTAIN
        }
        val evidence = mutableListOf<EvidenceItem>()
        if (a != null) evidence += EvidenceItem("深伪模型", "deepfake_v2 ${fmt(a)}", a >= 0.5f)
        if (b != null) evidence += EvidenceItem("跨域模型", "ai_vs_df_vs_real ${fmt(b)}", b >= 0.5f)
        if (!agree && a != null && b != null) {
            evidence += EvidenceItem("模型分歧", "两模型结论相反，按不确定处理", false)
        }
        evidence += EvidenceItem("适用范围", "整图判断，未做人脸裁剪；对换脸敏感，对纯文生图不敏感", true)
        return Decision(
            verdict, tier,
            when (verdict) {
                Verdict.AI -> SubLabel.EDITED
                Verdict.NOT_FOUND -> SubLabel.NONE
                else -> SubLabel.UNKNOWN
            },
            evidence, byId.mapValues { it.value.aiProb },
            "人脸专项 · 均分 ${fmt(score)}"
        )
    }

    /** Mesmer 专项：三档输出直接映射，不做六类细分 */
    private fun mesmerDecision(byId: Map<String, ModelOutput>): Decision {
        val raw = byId["mesmer"] ?: return Decision(
            Verdict.UNCERTAIN, Tier.UNCERTAIN, SubLabel.UNKNOWN,
            listOf(EvidenceItem("模型未就绪", "Mesmer 需要下载全部 6 个组件，请到「模型」页查看", false)),
            emptyMap(), "Mesmer 未就绪")
        if (!raw.ok) return Decision(
            Verdict.UNCERTAIN, Tier.UNCERTAIN, SubLabel.UNKNOWN,
            listOf(EvidenceItem("推理失败", raw.error ?: "Mesmer 运行失败", false)),
            byId.mapValues { it.value.aiProb }, "Mesmer 推理失败")
        val p = raw.aiProb   // 0.5=不确定线，0.9=AI 线（展示分，非校准概率）
        val verdict = when {
            p >= 0.9f -> Verdict.AI
            p >= 0.5f -> Verdict.UNCERTAIN
            else -> Verdict.NOT_FOUND
        }
        val tier = when {
            p >= 0.95f -> Tier.HIGH
            p >= 0.9f -> Tier.MEDIUM
            p <= 0.1f -> Tier.LOW
            else -> Tier.UNCERTAIN
        }
        return Decision(
            verdict, tier,
            when (verdict) {
                Verdict.AI -> SubLabel.PURE_GEN
                Verdict.NOT_FOUND -> SubLabel.NONE
                else -> SubLabel.UNKNOWN
            },
            listOf(
                EvidenceItem("Mesmer 融合分", "展示分 ${fmt(p)}（0.5=不确定线，0.9=AI 线）", p >= 0.5f),
                EvidenceItem("适用范围", "五视图双骨干，测评中优于 Smaug；画作可能误报，分数仅作提示", true)
            ),
            byId.mapValues { it.value.aiProb },
            "Mesmer · 展示分 ${fmt(p)}"
        )
    }

    /** 场景专项：新闻/摄影与 SDXL 场景模型，参考结论 */
    private fun sceneDecision(byId: Map<String, ModelOutput>): Decision {
        val usable = SCENE_IDS.mapNotNull { id ->
            byId[id]?.takeIf { it.ok }?.aiProb?.let { id to it }
        }
        if (usable.isEmpty()) {
            return notReady("场景模型未安装", "场景专项需要 mirage_siglip2 或 sdxl_detector，请到「模型」页下载", byId)
        }
        return consensusDecision(
            usable, byId, "场景共识",
            "场景模型只对新闻/摄影与 SDXL 域有效，结论仅作参考，不替代标准检测"
        )
    }

    /** 细节取证：高分辨率与纹理模型出结论，NPR 只作证据 */
    private fun detailDecision(byId: Map<String, ModelOutput>): Decision {
        val usable = DETAIL_IDS.mapNotNull { id ->
            byId[id]?.takeIf { it.ok }?.aiProb?.let { id to it }
        }
        if (usable.isEmpty()) {
            return notReady("细节模型未安装", "细节取证需要 community_vits384 或 convnext_t，请到「模型」页下载", byId)
        }
        val extra = mutableListOf<EvidenceItem>()
        byId["npr"]?.takeIf { it.ok }?.let {
            extra += EvidenceItem(
                "重采样痕迹",
                "NPR ${fmt(it.aiProb)}" + if (it.aiProb >= 0.5f) "（偏高，疑二次保存/编辑）" else "（低）",
                it.aiProb >= 0.5f
            )
        }
        return consensusDecision(
            usable, byId, "细节共识",
            "高分辨率与纹理模型判断局部细节是否像生成图；NPR 只作解释，不参与投票",
            extra
        )
    }

    /** 经典模型组：六个经典/CLIP 检测器 + 反向模型对照 */
    private fun classicDecision(byId: Map<String, ModelOutput>): Decision {
        val usable = CLASSIC_IDS.mapNotNull { id ->
            val o = byId[id]?.takeIf { it.ok } ?: return@mapNotNull null
            // umm_vitb 系统性反向，翻转到 AI 方向后再参与投票
            id to (if (id == "umm_vitb") 1f - o.aiProb else o.aiProb)
        }
        if (usable.isEmpty()) {
            return notReady("经典模型未安装", "经典模型组需要至少一个 CNN/CLIP 检测器，请到「模型」页下载或导入", byId)
        }
        // 只有反向模型时不给结论，避免单独用 umm 的反向分数下判断
        if (usable.none { it.first != "umm_vitb" }) {
            return notReady("经典模型不足", "当前只安装了反向对照模型 umm_vitb，需再安装至少一个 CNN/CLIP 检测器", byId)
        }
        return consensusDecision(
            usable, byId, "经典模型共识",
            "六个经典模型稳健投票，umm_vitb 已按反向模型翻转；结论仅作参考"
        )
    }

    /**
     * 通用共识：两个模型取均值，三个及以上取中位数；
     * 至少 60% 同向且中心分超过 0.65 才判 AI，避免单个模型带偏。
     */
    private fun consensusDecision(
        usable: List<Pair<String, Float>>,
        byId: Map<String, ModelOutput>,
        title: String,
        note: String,
        extraEvidence: List<EvidenceItem> = emptyList(),
    ): Decision {
        val scores = usable.map { it.second }.sorted()
        val center = if (scores.size <= 2) scores.average().toFloat() else scores[scores.size / 2]
        val pos = usable.count { it.second >= 0.5f }
        val ratio = pos.toFloat() / usable.size
        val tier = when {
            center >= 0.65f && ratio >= 0.6f -> Tier.MEDIUM
            center <= 0.35f && ratio <= 0.4f -> Tier.LOW
            else -> Tier.UNCERTAIN
        }
        val verdict = when (tier) {
            Tier.MEDIUM -> Verdict.AI
            Tier.LOW -> Verdict.NOT_FOUND
            else -> Verdict.UNCERTAIN
        }
        val evidence = usable.sortedByDescending { it.second }.map { (id, p) ->
            EvidenceItem(
                registry.get(id)?.name ?: id,
                "$id ${fmt(p)}" + if (id == "umm_vitb") "（已按反向模型翻转）" else "",
                p >= 0.5f
            )
        }.toMutableList()
        evidence += extraEvidence
        evidence += EvidenceItem("组合说明", note, true)
        return Decision(
            verdict, tier,
            if (verdict == Verdict.NOT_FOUND) SubLabel.NONE else SubLabel.UNKNOWN,
            evidence, byId.mapValues { it.value.aiProb },
            "$title ${pos}/${usable.size} · 中心分 ${fmt(center)}"
        )
    }

    private fun notReady(title: String, detail: String, byId: Map<String, ModelOutput>): Decision =
        Decision(Verdict.UNCERTAIN, Tier.UNCERTAIN, SubLabel.UNKNOWN,
            listOf(EvidenceItem(title, detail, false)),
            byId.mapValues { it.value.aiProb }, title)

    private fun fmt(v: Float) = String.format("%.2f", v)

    /** TruFor 模式：只有 det 与 mask 统计，不产出六类 */
    private fun forensicDecision(byId: Map<String, ModelOutput>): Decision {
        val raw = byId["trufor"]
            ?: return Decision(Verdict.UNCERTAIN, Tier.UNCERTAIN, SubLabel.UNKNOWN,
                listOf(EvidenceItem("模型未安装", "编辑取证需要 TruFor，请到模型管理导入 trufor.onnx", false)),
                emptyMap(), "模型未安装")
        if (!raw.ok) {
            return Decision(Verdict.UNCERTAIN, Tier.UNCERTAIN, SubLabel.UNKNOWN,
                listOf(EvidenceItem("推理失败", raw.error ?: "TruFor 运行失败，无法给出取证结论", false)),
                byId.mapValues { it.value.aiProb }, "TruFor 推理失败")
        }
        val det = raw.aiProb
        val tier = when {
            det >= 0.85f -> Tier.HIGH
            det >= 0.60f -> Tier.MEDIUM
            else -> Tier.LOW
        }
        val verdict = when (tier) {
            Tier.HIGH, Tier.MEDIUM -> Verdict.AI
            Tier.LOW -> Verdict.NOT_FOUND
            else -> Verdict.UNCERTAIN
        }
        return Decision(
            verdict, tier,
            when (verdict) {
                Verdict.AI -> SubLabel.EDITED
                Verdict.NOT_FOUND -> SubLabel.NONE
                else -> SubLabel.UNKNOWN
            },
            listOf(
                EvidenceItem("编辑痕迹", "TruFor det ${String.format("%.2f", det)}", det >= 0.6f),
                EvidenceItem("适用说明", "仅判断拼接/修补，不代表 AI 生成；自然风景可能误报", true)
            ),
            byId.mapValues { it.value.aiProb },
            "编辑取证 · det ${String.format("%.2f", det)}"
        )
    }

    /** 简单的方差比，用于"M3 分块均匀性"判断（0=均匀，1=极不均匀） */
    fun uniformity(tiles: List<TileScore>): Float {
        if (tiles.size < 3) return 0f
        val s = tiles.map { it.score }
        val mean = s.average().toFloat()
        val sd = sqrt(s.sumOf { ((it - mean) * (it - mean)).toDouble() } / s.size).toFloat()
        return (sd / (mean + 1e-6f)).coerceIn(0f, 1f)
    }

    companion object {
        /** 场景类模型：新闻/摄影与 SDXL 域 */
        val SCENE_IDS = listOf("mirage_siglip2", "sdxl_detector")

        /** 细节取证模型：高分辨率与纹理 */
        val DETAIL_IDS = listOf("community_vits384", "convnext_t")

        /** 经典 CNN/CLIP 模型 + 反向对照 */
        val CLASSIC_IDS = listOf(
            "capcheck_vitb", "distilled_vits", "resnet50", "ateeqq_siglip",
            "prithiv_siglip2", "univfd", "umm_vitb"
        )
    }
}

/** 归一化坐标 -> 九宫格方位名（0..1） */
internal fun regionName(cx: Float, cy: Float): String {
    val hx = if (cx < 1f / 3f) "左" else if (cx < 2f / 3f) "中" else "右"
    val hy = if (cy < 1f / 3f) "上" else if (cy < 2f / 3f) "中" else "下"
    return if (hx == "中" && hy == "中") "中部" else "$hx$hy"
}
