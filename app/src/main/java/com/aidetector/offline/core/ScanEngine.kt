package com.aidetector.offline.core

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

enum class ScanMode(val cn: String, val desc: String) {
    QUICK("极速筛查", "openfake + DINOv2，约 0.3s，判断方向"),
    STANDARD("标准检测", "主判据 + 难例 + 三个佐证 + NPR，六类标签，默认"),
    DEEP("精细分析", "标准检测 + 512 分块，定位局部异常"),
    PURE_GEN("纯生成专项", "五个生成检测器联合，含 Mesmer（较慢）"),
    EDIT_FORENSIC("编辑取证", "TruFor det 判据 + 异常定位框（需导入）"),
    FACE("人脸专项", "深伪双模型整图判断，AI 阈值 0.75"),
    MESMER("Mesmer 专项", "双骨干五视图融合，强于 Smaug；含局部热点（较慢）"),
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
    @Volatile private var mesmerSpread: Float? = null

    fun mesmerReady(): Boolean = mesmer.isReady()

    fun releaseMesmer() = mesmer.releaseAll()

    /**
     * 各模式实际跑的模型。
     *
     * 组合原则（避免准确度下降）：
     *  - 只把 AUC≥0.54 或可翻转的模型放进投票；恒定高分 / AUC≈0.5 的模型只在「对比」里展示
     *  - 反向模型（capcheck/community/ateeqq/univfd/umm）由 ScanEngine 统一 1-p 归一化
     *  - STANDARD 不再默认加载 Mesmer（1.6GB / 5~10s）；Mesmer 由专项模式显式触发，
     *    否则默认模式在低端机上必然超时或 OOM，等于不可用
     */
    fun modelsFor(mode: ScanMode, custom: List<String> = emptyList()): List<ModelSpec> = when (mode) {
        ScanMode.QUICK -> {
            val core = listOfNotNull(registry.primary(), registry.hardSupport())
                .filter { registry.isReady(it) }
            if (core.isNotEmpty()) core
            else listOfNotNull(registry.get("lpx_swinv2"), registry.get("nyuad_vitb"))
                .filter { registry.isReady(it) }
        }
        ScanMode.STANDARD -> standardIds().mapNotNull { registry.get(it) }
        ScanMode.DEEP -> standardIds().mapNotNull { registry.get(it) }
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

    /** SDET 标准组合：主判据 + 难例 + 三个佐证 + NPR（不含 Mesmer） */
    private fun standardIds(): List<String> = buildList {
        add(ModelRegistry.DEFAULT_PRIMARY)
        add(ModelRegistry.DEFAULT_HARD)
        addAll(ModelRegistry.SUPPORT_IDS.filter { it != "mesmer" })
        add("npr")
    }

    private val slowModes = setOf(ScanMode.SCENE, ScanMode.DETAIL, ScanMode.CLASSIC)

    suspend fun scan(
        mode: ScanMode,
        bmp: Bitmap,
        customIds: List<String> = emptyList(),
        onStep: (String, Int, Int) -> Unit = { _, _, _ -> },
        metaEvidence: List<EvidenceItem> = emptyList(),
    ): ScanResult = withContext(Dispatchers.Default) {
        val t0 = System.currentTimeMillis()
        // Mesmer 会话约 1.6GB：只在离开需要它的模式时释放一次，
        // 连续同类检测不会反复加载（旧实现每次 STANDARD 都释放再重载）
        if (mode != ScanMode.MESMER && mode != ScanMode.PURE_GEN && mesmerSpread != null) {
            mesmer.releaseAll()
            mesmerSpread = null
            ort.setReserved(0)
        }
        val warnings = mutableListOf<String>()
        val specs = modelsFor(mode, customIds).filter { registry.isReady(it) }
        if (specs.isEmpty()) {
            val decision = when (mode) {
                ScanMode.EDIT_FORENSIC -> forensicDecision(emptyMap(), null)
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
                mesmerSpread = if (r.ok) r.viewSpread else null
                if (r.ok) ort.setReserved(mesmer.residentBytes())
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
                val out = normalize(spec, ort.run(spec, bmp, cap))
                outputs += out
                if (!out.ok) warnings += "${spec.name}: ${out.error}"
                // 这些模式动辄 2GB+ 权重，逐个释放，避免连续加载把内存顶满
                if (mode in slowModes) ort.release(spec.id)
            }
        }
        if (mode == ScanMode.STANDARD && registry.get("mesmer")?.let { registry.isReady(it) } == true) {
            warnings += "本模式未启用 Mesmer（1.6GB）；需要更强结论请用「Mesmer 专项」"
        }

        var tiles = emptyList<TileScore>()
        var hotspot = 0f
        if (mode == ScanMode.DEEP) {
            val primarySpec = registry.primary()
            if (primarySpec != null && registry.isReady(primarySpec) && max(bmp.width, bmp.height) > 768) {
                val (t, h) = tileScan(bmp, primarySpec)
                tiles = t; hotspot = h
            }
        }

        val forensic = if (mode == ScanMode.DEEP || mode == ScanMode.STANDARD) {
            runCatching { Forensic.analyze(bmp) }.getOrNull()
        } else null
        // 元数据声明（C2PA/IPTC/XMP）放最前：信息性证据，任何模式都可携带
        var forensics = metaEvidence + (forensic?.let { runCatching { Forensic.describe(it) }.getOrDefault(emptyList()) } ?: emptyList())

        val boxes = mutableListOf<HotspotBox>()
        var truforDet: Float? = null
        if (mode == ScanMode.EDIT_FORENSIC) {
            truforDet = ort.consumeTruforDet() ?: outputs.firstOrNull { it.modelId == "trufor" }?.takeIf { it.ok }?.aiProb
            // 官方 npz 还输出 conf（模型置信度）与 np++（Noiseprint++ 指纹），补全为取证证据
            val confMean = ort.consumeTruforConfMean()
            val npp = ort.consumeTruforNpp()
            if (confMean != null) {
                forensics = forensics + EvidenceItem(
                    "模型置信度",
                    "TruFor conf 均值 ${fmt(confMean)}（官方逐像素置信度经 sigmoid 后的平均；偏低说明异常图整体不可靠）",
                    confMean >= 0.5f
                )
            }
            if (npp != null) {
                forensics = forensics + EvidenceItem(
                    "噪声指纹",
                    "Noiseprint++ 能量均值 ${fmt(npp.mean)}、峰值 ${fmt(npp.peak)}，峰值位于指纹图 (${npp.peakX},${npp.peakY})；高能区通常对应拼接/修补边界",
                    false
                )
            }
            val loc = ort.consumeTruforLoc()
            if (loc != null && loc.isNotEmpty()) {
                // 定位图是 512x512（输入被拉伸），按比例映射回原图
                val side = sqrt(loc.size.toFloat()).roundToInt()
                val w = if (side * side == loc.size) side else 512
                val h = if (w == 0) 0 else loc.size / w
                TruFor.boxes(loc, w, h, bmp.width, bmp.height).forEach { b ->
                    boxes += HotspotBox(Rect(b.left, b.top, b.right, b.bottom), b.score, "trufor")
                }
            }
        }
        // 精细分析：分块热点落为可见证据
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

        val supportIds = ModelRegistry.SUPPORT_IDS
        val byId = outputs.associateBy { it.modelId }
        val tileStats = if (tiles.isNotEmpty()) Classifier.tilesFrom(tiles.map { it.score }) else null
        val extra = DecisionEngine.Extra(
            tiles = tileStats,
            viewSpread = mesmerSpread,
            truforDet = truforDet,
            noiseInconsistency = forensic?.noiseInconsistency,
            blockiness = forensic?.blockiness,
        )
        val decision = when (mode) {
            ScanMode.EDIT_FORENSIC -> forensicDecision(byId, truforDet)
            ScanMode.FACE -> faceDecision(byId)
            ScanMode.MESMER -> mesmerDecision(byId)
            ScanMode.SCENE -> sceneDecision(byId)
            ScanMode.DETAIL -> detailDecision(byId)
            ScanMode.CLASSIC -> classicDecision(byId)
            else -> DecisionEngine.decide(byId, supportIds, hotspot, extra)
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

    /** 反向模型统一归一化：翻转后所有下游都按"越高越像 AI"处理 */
    private fun normalize(spec: ModelSpec, out: ModelOutput): ModelOutput {
        if (!spec.flip || !out.ok) return out
        val p = (1f - out.aiProb).coerceIn(0f, 1f)
        return out.copy(aiProb = p, probs = floatArrayOf(p, 1f - p), flipped = true)
    }

    /**
     * 后台计算 Mesmer 局部热点（不阻塞主结论）。
     * 返回框、证据与分块统计（统计用于把 UNKNOWN 升级为局部重绘）。
     */
    suspend fun mesmerHotspots(bmp: Bitmap): Triple<List<HotspotBox>, List<EvidenceItem>, Classifier.Tiles?> =
        withContext(Dispatchers.Default) {
            val hm = mesmer.heatmap(bmp)
            Triple(hm.boxes, hm.evidence, hm.summary)
        }

    /** 分块：512 tile / 50% overlap，只跑主判据，返回热点集中度（最多 36 块，防止大图跑上百次） */
    private fun tileScan(bmp: Bitmap, spec: ModelSpec): Pair<List<TileScore>, Float> {
        val tile = 512
        val step = tile / 2
        val maxTiles = 36
        val scores = mutableListOf<TileScore>()
        var y = 0
        outer@ while (y < bmp.height) {
            var x = 0
            while (x < bmp.width) {
                val w = min(tile, bmp.width - x)
                val h = min(tile, bmp.height - y)
                if (w >= 128 && h >= 128) {
                    val crop = Bitmap.createBitmap(bmp, x, y, w, h)
                    val out = ort.run(spec, crop)
                    if (crop !== bmp) crop.recycle()
                    if (out.ok) scores += TileScore(Rect(x, y, x + w, y + h), out.aiProb)
                    if (scores.size >= maxTiles) break@outer
                }
                x += step
            }
            y += step
        }
        val stats = Classifier.tilesFrom(scores.map { it.score }) ?: return scores to 0f
        return scores to stats.hotspot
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
        // 官方三类输出 AI / Deepfake / Real：单独拆出 Deepfake 分量，区分"换脸"与"整图生成"
        val bOut = byId["ai_vs_df_vs_real"]?.takeIf { it.ok }
        if (bOut != null && bOut.probs.size >= 3) {
            val df = bOut.probs[1]
            evidence += EvidenceItem(
                "深伪分量",
                "p(Deepfake) ${fmt(df)}" + if (df >= 0.5f) "（偏换脸/局部伪造）" else "（偏低）",
                df >= 0.5f
            )
        }
        if (!agree && a != null && b != null) {
            evidence += EvidenceItem("模型分歧", "两模型结论相反，按不确定处理", false)
        }
        evidence += EvidenceItem("适用范围", "整图判断，未做人脸裁剪；对换脸敏感，对纯文生图不敏感", true)
        // 人脸专项不区分生成类型，避免把换脸误标成"完全生成"
        val label = if (verdict == Verdict.NOT_FOUND) SubLabel.NONE else SubLabel.UNKNOWN
        return Decision(
            verdict, tier, label, evidence, byId.mapValues { it.value.aiProb },
            "人脸专项 · 均分 ${fmt(score)}"
        )
    }

    /** Mesmer 专项：三档输出直接映射，六分类按分数与视图分歧给参考 */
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
        val signals = Classifier.Signals(primary = p, viewSpread = mesmerSpread)
        val label = Classifier.classify(verdict, signals)
        return Decision(
            verdict, tier, label,
            listOf(
                EvidenceItem("Mesmer 融合分", "展示分 ${fmt(p)}（0.5=不确定线，0.9=AI 线）", p >= 0.5f),
                EvidenceItem("五视图一致性", "视图 logit 极差 ${fmt(mesmerSpread ?: 0f)}（越大说明局部与整体越不一致）", (mesmerSpread ?: 0f) < 1.2f),
                EvidenceItem("适用范围", "五视图双骨干，测评中优于 Smaug；画作可能误报，分数仅作提示", true)
            ),
            byId.mapValues { it.value.aiProb },
            "Mesmer · 展示分 ${fmt(p)}"
        )
    }

    /** 场景专项：新闻/摄影与 SDXL 场景模型，参考结论 */
    private fun sceneDecision(byId: Map<String, ModelOutput>): Decision {
        val usable = Consensus.usable(SCENE_IDS.mapNotNull { registry.get(it) }, byId)
        if (usable.isEmpty()) {
            return notReady("场景模型未安装", "场景专项需要 mirage_siglip2 或 sdxl_detector，请到「模型」页下载", byId)
        }
        return consensusDecision(usable, byId, "场景共识",
            "场景模型只对新闻/摄影与 SDXL 域有效，结论仅作参考，不替代标准检测")
    }

    /** 细节取证：高分辨率与纹理模型出结论，NPR 只作证据 */
    private fun detailDecision(byId: Map<String, ModelOutput>): Decision {
        val usable = Consensus.usable(DETAIL_IDS.mapNotNull { registry.get(it) }, byId)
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
        return consensusDecision(usable, byId, "细节共识",
            "高分辨率与纹理模型判断局部细节是否像生成图；NPR 只作解释，不参与投票", extra)
    }

    /** 经典模型组：六个经典/CLIP 检测器 + 反向模型对照 */
    private fun classicDecision(byId: Map<String, ModelOutput>): Decision {
        val usable = Consensus.usable(CLASSIC_IDS.mapNotNull { registry.get(it) }, byId)
        if (usable.isEmpty()) {
            return notReady("经典模型未安装", "经典模型组需要至少一个 CNN/CLIP 检测器，请到「模型」页下载或导入", byId)
        }
        // 只有反向模型时不给结论
        if (usable.none { it.first.id != "umm_vitb" }) {
            return notReady("经典模型不足", "当前只安装了反向对照模型 umm_vitb，需再安装至少一个 CNN/CLIP 检测器", byId)
        }
        return consensusDecision(usable, byId, "经典模型共识",
            "经典模型按 AUC 加权投票，反向模型已翻转；结论仅作参考")
    }

    /**
     * 通用共识：AUC 加权中心分 + 加权同向比例。
     * 权重来自 Consensus.weight（AUC 0.5 -> 0），弱模型不会把结论带偏。
     */
    private fun consensusDecision(
        usable: List<Pair<ModelSpec, Float>>,
        byId: Map<String, ModelOutput>,
        title: String,
        note: String,
        extraEvidence: List<EvidenceItem> = emptyList(),
    ): Decision {
        val r = Consensus.decide(usable)
        val evidence = usable.sortedByDescending { it.second }.map { (spec, p) ->
            val raw = byId[spec.id]
            EvidenceItem(
                spec.name,
                "AI 方向 ${fmt(p)} · 权重 ${fmt(Consensus.weight(spec.auc))}" +
                        if (raw?.flipped == true) " · 已按反向模型翻转" else "",
                p >= 0.5f
            )
        }.toMutableList()
        evidence += extraEvidence
        evidence += EvidenceItem("组合说明", note, true)
        if (r.note.isNotEmpty()) evidence += EvidenceItem("置信度说明", r.note, false)
        // 场景/细节/经典组合只回答"是否 AI"，不做六类细分
        val label = if (r.verdict == Verdict.NOT_FOUND) SubLabel.NONE else SubLabel.UNKNOWN
        return Decision(
            r.verdict, r.tier, label,
            evidence, byId.mapValues { it.value.aiProb },
            "$title ${r.positive}/${r.total} · 加权中心分 ${fmt(r.center)}"
        )
    }

    private fun notReady(title: String, detail: String, byId: Map<String, ModelOutput>): Decision =
        Decision(Verdict.UNCERTAIN, Tier.UNCERTAIN, SubLabel.UNKNOWN,
            listOf(EvidenceItem(title, detail, false)),
            byId.mapValues { it.value.aiProb }, title)

    private fun fmt(v: Float) = String.format("%.2f", v)

    /** TruFor 模式：det 判方向，loc 出定位框；只判拼接/修补，不判"AI 生成" */
    private fun forensicDecision(byId: Map<String, ModelOutput>, detOverride: Float?): Decision {
        val raw = byId["trufor"]
            ?: return Decision(Verdict.UNCERTAIN, Tier.UNCERTAIN, SubLabel.UNKNOWN,
                listOf(EvidenceItem("模型未安装", "编辑取证需要 TruFor，请到模型管理导入 trufor.onnx", false)),
                emptyMap(), "模型未安装")
        if (!raw.ok) {
            return Decision(Verdict.UNCERTAIN, Tier.UNCERTAIN, SubLabel.UNKNOWN,
                listOf(EvidenceItem("推理失败", raw.error ?: "TruFor 运行失败，无法给出取证结论", false)),
                byId.mapValues { it.value.aiProb }, "TruFor 推理失败")
        }
        val det = detOverride ?: raw.aiProb
        // TruFor 的 det 是"被篡改"的概率，0.5 是官方判决线；这里 0.60 起给中等置信
        val tier = when {
            det >= 0.85f -> Tier.HIGH
            det >= 0.60f -> Tier.MEDIUM
            det <= 0.40f -> Tier.LOW
            else -> Tier.UNCERTAIN
        }
        val verdict = when (tier) {
            Tier.HIGH, Tier.MEDIUM -> Verdict.AI
            Tier.LOW -> Verdict.NOT_FOUND
            else -> Verdict.UNCERTAIN
        }
        val evidence = mutableListOf<EvidenceItem>()
        evidence += EvidenceItem("篡改分数", "TruFor det ${fmt(det)}（sigmoid 后，0.5 为官方判决线）", det >= 0.6f)
        evidence += EvidenceItem("适用说明", "仅判断拼接/修补/局部篡改，不代表 AI 生成；自然风景可能误报", true)
        if (det in 0.4f..0.6f) evidence += EvidenceItem("临界值", "分数在判决线附近，建议结合原图人工复核", false)
        return Decision(
            verdict, tier,
            when (verdict) {
                Verdict.AI -> SubLabel.EDITED
                Verdict.NOT_FOUND -> SubLabel.NONE
                else -> SubLabel.UNKNOWN
            },
            evidence, byId.mapValues { it.value.aiProb },
            "编辑取证 · det ${fmt(det)}"
        )
    }

    companion object {
        /** 场景类模型：新闻/摄影与 SDXL 域 */
        val SCENE_IDS = listOf("mirage_siglip2", "sdxl_detector")

        /** 细节取证模型：高分辨率与纹理 */
        val DETAIL_IDS = listOf("community_vits384", "convnext_t")

        /** 经典 CNN/CLIP 模型 + 反向对照（vote=false 的模型不参与投票） */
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
