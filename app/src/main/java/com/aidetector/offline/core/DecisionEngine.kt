package com.aidetector.offline.core

enum class Tier(val cn: String) { HIGH("高"), MEDIUM("中"), LOW("低"), UNCERTAIN("不确定") }

enum class Verdict(val cn: String) {
    AI("AI 生成"),
    NOT_FOUND("未发现 AI 痕迹"),
    UNCERTAIN("无法确定")
}

enum class SubLabel(val cn: String) {
    PURE_GEN("完全生成"),
    EDITED("AI 编辑"),
    INPAINT("AI 局部重绘"),
    MIXED("混合"),
    NONE(""),
    UNKNOWN("类型未定")
}

data class EvidenceItem(val title: String, val detail: String, val positive: Boolean)

data class Decision(
    val verdict: Verdict,
    val tier: Tier,
    val label: SubLabel,
    val evidence: List<EvidenceItem>,
    val scores: Map<String, Float>,
    val headlineDetail: String,
)

/**
 * 三层证据判定：
 *  第一层 主判据（openfake，缺失时降级 LPX）决定方向
 *  第二层 佐证与难例补充决定置信度 k
 *  第三层 NPR / 取证 / 分块只做解释与六分类
 *
 * 六分类交给 [Classifier]，不再把 NPR 当必要条件：
 * 旧实现里 NPR 未安装时"完全生成"永远判不出来，且整图全 AI 会被误判成局部重绘。
 */
object DecisionEngine {

    /** Mesmer 展示分 0.5=不确定线、0.9=AI 线，佐证阈值与其他模型不同 */
    private fun supportThreshold(id: String) = if (id == "mesmer") 0.90f else SUPPORT_TH

    const val PRIMARY_TH = 0.50f
    const val PRIMARY_STRONG = 0.80f
    const val PRIMARY_PURE_GEN = 0.75f
    const val HARD_TH = 0.70f
    const val HARD_MIN_PRIMARY = 0.25f
    const val LOW_TH = 0.15f
    const val SUPPORT_TH = 0.50f

    /** 判决之外的补充信号，用于六分类 */
    data class Extra(
        val tiles: Classifier.Tiles? = null,
        val viewSpread: Float? = null,
        val truforDet: Float? = null,
        val noiseInconsistency: Float? = null,
        val blockiness: Float? = null,
    )

    fun decide(
        outputs: Map<String, ModelOutput>,
        supportIds: List<String>,
        hotspot: Float = 0f,
        extra: Extra = Extra(),
    ): Decision {
        // 只采信推理成功的输出：失败项 aiProb 为 0，若参与判定会被误当成"确认非 AI"
        val o = outputs[ModelIds.PRIMARY]?.takeIf { it.ok }?.aiProb
        val d = outputs[ModelIds.HARD]?.takeIf { it.ok }?.aiProb
        val npr = outputs["npr"]?.takeIf { it.ok }?.aiProb

        val supportEntries = supportIds.mapNotNull { id ->
            outputs[id]?.takeIf { it.ok }?.let { id to it.aiProb }
        }
        val supportScores = supportEntries.map { it.second }
        val k = supportEntries.count { (id, p) -> p >= supportThreshold(id) }
        val maxSupport = supportScores.maxOrNull() ?: 0f

        val evidence = mutableListOf<EvidenceItem>()

        // 主判据缺失时降级到 LPX（旧规则），并标注
        if (o == null) {
            val lpx = outputs["lpx_swinv2"]?.takeIf { it.ok }?.aiProb
            if (lpx != null) {
                evidence += EvidenceItem("主判据缺失", "openfake 未加载，改用 LPX 判定，置信度下调一档", false)
                return fallbackLpx(lpx, supportEntries, npr, evidence, outputs, hotspot, extra)
            }
            return Decision(
                Verdict.UNCERTAIN, Tier.UNCERTAIN, SubLabel.UNKNOWN,
                listOf(EvidenceItem("模型不足", "主判据未就绪，无法给出结论。请到「模型」页下载 LPX，或导入 openfake 模型包。", false)),
                outputs.mapValues { it.value.aiProb }, "主判据未就绪"
            )
        }

        var tier = when {
            // 极强主判据 + 至少一个佐证
            o >= 0.85f && k >= 1 -> Tier.HIGH
            o >= PRIMARY_STRONG && k >= 2 -> Tier.HIGH
            o >= 0.70f && k >= 3 -> Tier.HIGH
            // 主判据过线即中等；DINOv2 只有在主判据不弱时才可单独托底
            o >= PRIMARY_TH -> Tier.MEDIUM
            d != null && d >= HARD_TH && o >= HARD_MIN_PRIMARY -> Tier.MEDIUM
            o <= LOW_TH && maxSupport <= 0.45f && (d == null || d <= 0.40f) -> Tier.LOW
            else -> Tier.UNCERTAIN
        }

        // 降级规则
        var downgraded = false
        if (npr != null && npr > 0.75f && o > 0.80f) {
            if (tier == Tier.HIGH) { tier = Tier.MEDIUM; downgraded = true }
            else if (tier == Tier.MEDIUM) { tier = Tier.UNCERTAIN; downgraded = true }
            evidence += EvidenceItem("强重采样痕迹", "NPR ${fmt(npr)}，更像相机优化或二次保存，不像原生生成", false)
        }
        val umm = outputs["umm_vitb"]?.takeIf { it.ok }?.aiProb
        if (umm != null && umm < 0.15f && o > 0.5f) {
            if (tier == Tier.HIGH) { tier = Tier.MEDIUM; downgraded = true }
            else if (tier == Tier.MEDIUM) { tier = Tier.UNCERTAIN; downgraded = true }
            evidence += EvidenceItem("反向模型反对", "umm ${fmt(umm)} 认为不像 AI，方向冲突", false)
        }

        val verdict = when (tier) {
            Tier.HIGH, Tier.MEDIUM -> Verdict.AI
            Tier.LOW -> Verdict.NOT_FOUND
            Tier.UNCERTAIN -> Verdict.UNCERTAIN
        }

        val signals = Classifier.Signals(
            primary = o,
            npr = npr,
            trufor = extra.truforDet,
            noiseInconsistency = extra.noiseInconsistency,
            blockiness = extra.blockiness,
            tiles = extra.tiles,
            viewSpread = extra.viewSpread,
        )
        val label = Classifier.classify(verdict, signals)

        // 证据
        evidence.add(
            0,
            EvidenceItem(
                "生成器指纹",
                "openfake ${fmt(o)}" + if (o >= PRIMARY_PURE_GEN) "（强）" else if (o >= PRIMARY_TH) "（中）" else "（弱）",
                o >= PRIMARY_TH
            )
        )
        if (d != null) {
            evidence += EvidenceItem(
                "难例补充",
                "DINOv2 ${fmt(d)}" + if (d >= HARD_TH) "（命中）" else "（未命中）",
                d >= HARD_TH && o >= HARD_MIN_PRIMARY
            )
        }
        if (supportScores.isNotEmpty()) {
            evidence += EvidenceItem(
                "跨域一致",
                "佐证 ${k}/${supportScores.size} 同向（LPX/NYUAD/Nahrawy 等）",
                k >= 1
            )
        }
        if (npr != null) {
            evidence += EvidenceItem(
                "重采样痕迹",
                "NPR ${fmt(npr)}" + if (npr >= 0.5f) "（偏高，可能经过编辑或重保存）" else "（低）",
                npr >= 0.5f
            )
        }
        // NYUAD 三类输出（dalle/real/sd）的生成器归因：官方契约 note "3-class: dalle/real/sd"
        val nyuad = outputs["nyuad_vitb"]?.takeIf { it.ok }
        if (nyuad != null && nyuad.probs.size >= 3 && nyuad.aiProb >= 0.5f) {
            val dalle = nyuad.probs[0]
            val sd = nyuad.probs[2]
            evidence += EvidenceItem(
                "生成器归因",
                "NYUAD：DALL·E ${fmt(dalle)} / StableDiffusion ${fmt(sd)}，更接近 " +
                        if (dalle >= sd) "DALL·E 类" else "扩散模型（SD）类",
                true
            )
        }
        if (hotspot > 0f) {
            evidence += EvidenceItem("局部异常", "分块热点集中度 ${fmt(hotspot)}", hotspot >= 0.5f)
        }
        val reason = labelReason(label, signals)
        if (reason.isNotEmpty()) evidence += EvidenceItem("分类依据", reason, true)

        val detail = buildString {
            append("主判据 ")
            append(fmt(o))
            if (supportScores.isNotEmpty()) { append(" · 佐证 "); append(k); append(" 同向") }
            if (d != null && d >= HARD_TH) append(" · DINOv2 命中")
            if (downgraded) append(" · 已降级")
        }

        return Decision(verdict, tier, label, evidence, outputs.mapValues { it.value.aiProb }, detail)
    }

    private fun labelReason(label: SubLabel, s: Classifier.Signals): String = when (label) {
        SubLabel.PURE_GEN -> "整图一致呈现生成器指纹" + if (s.npr != null) "，重采样痕迹低" else ""
        SubLabel.INPAINT -> "只有局部窗口呈强生成特征，整体分数不高"
        SubLabel.EDITED -> "整体呈生成特征，同时存在重采样/拼接痕迹"
        SubLabel.MIXED -> "生成与编辑痕迹并存（分块双峰或多种痕迹叠加）"
        else -> ""
    }

    private fun fallbackLpx(
        lpx: Float,
        supports: List<Pair<String, Float>>,
        npr: Float?,
        evidence: MutableList<EvidenceItem>,
        outputs: Map<String, ModelOutput>,
        hotspot: Float,
        extra: Extra,
    ): Decision {
        val k = supports.count { (id, p) -> p >= supportThreshold(id) }
        val tier = when {
            lpx >= 0.88f && k >= 1 -> Tier.HIGH
            lpx >= 0.80f && k >= 2 -> Tier.HIGH
            lpx >= 0.70f && k >= 1 -> Tier.MEDIUM
            lpx >= 0.55f && k >= 3 -> Tier.MEDIUM
            lpx <= 0.35f && (supports.maxOfOrNull { it.second } ?: 0f) <= 0.45f -> Tier.LOW
            else -> Tier.UNCERTAIN
        }
        val verdict = when (tier) {
            Tier.HIGH, Tier.MEDIUM -> Verdict.AI
            Tier.LOW -> Verdict.NOT_FOUND
            else -> Verdict.UNCERTAIN
        }
        evidence.add(0, EvidenceItem("生成器指纹（LPX）", "LPX ${fmt(lpx)}，主判据缺失，置信度已下调", lpx >= 0.7f))
        if (npr != null) evidence += EvidenceItem("重采样痕迹", "NPR ${fmt(npr)}", npr >= 0.5f)
        val signals = Classifier.Signals(
            primary = lpx, npr = npr, trufor = extra.truforDet,
            noiseInconsistency = extra.noiseInconsistency, blockiness = extra.blockiness,
            tiles = extra.tiles, viewSpread = extra.viewSpread,
        )
        val label = if (verdict == Verdict.AI) Classifier.classify(verdict, signals) else SubLabel.NONE
        return Decision(verdict, tier, label, evidence, outputs.mapValues { it.value.aiProb }, "降级判定 · LPX ${fmt(lpx)}")
    }

    private fun fmt(v: Float) = String.format("%.2f", v)
}
