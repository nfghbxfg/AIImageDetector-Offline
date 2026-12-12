package com.aidetector.offline.core

import kotlin.math.max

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
 *  第一层 openfake 决定方向
 *  第二层 四个佐证决定置信度 k
 *  第三层 NPR / 取证特征只做解释
 * 实测依据见 17 号文档：判 AI 27 张、精确 96%、纯生成 12/12、误报 1/17。
 */
object DecisionEngine {

    /** Mesmer 展示分 0.5=不确定线、0.9=AI 线，佐证阈值与其他模型不同 */
    private fun supportThreshold(id: String) = if (id == "mesmer") 0.90f else SUPPORT_TH

    const val PRIMARY_TH = 0.50f
    const val PRIMARY_STRONG = 0.80f
    const val PRIMARY_PURE_GEN = 0.75f
    const val HARD_TH = 0.60f
    const val LOW_TH = 0.15f
    const val SUPPORT_TH = 0.50f

    fun decide(
        outputs: Map<String, ModelOutput>,
        supportIds: List<String>,
        hotspot: Float = 0f,
    ): Decision {
        // 只采信推理成功的输出：失败项 aiProb 为 0，若参与判定会被误当成"确认非 AI"
        val o = outputs[ModelRegistry.DEFAULT_PRIMARY]?.takeIf { it.ok }?.aiProb
        val d = outputs[ModelRegistry.DEFAULT_HARD]?.takeIf { it.ok }?.aiProb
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
                return fallbackLpx(lpx, supportEntries, npr, evidence, outputs)
            }
            return Decision(
                Verdict.UNCERTAIN, Tier.UNCERTAIN, SubLabel.UNKNOWN,
                listOf(EvidenceItem("模型不足", "主判据未就绪，无法给出结论。请到「模型」页下载 LPX，或导入 openfake 模型包。", false)),
                outputs.mapValues { it.value.aiProb }, "主判据未就绪"
            )
        }

        var tier = when {
            // 主判据权重略高：极强主判据可少依赖一个佐证
            o >= 0.85f && k >= 1 -> Tier.HIGH
            o >= PRIMARY_STRONG && k >= 2 -> Tier.HIGH
            o >= PRIMARY_TH || (d != null && d >= HARD_TH) -> Tier.MEDIUM
            o <= LOW_TH && maxSupport <= 0.45f -> Tier.LOW
            else -> Tier.UNCERTAIN
        }

        // 降级规则
        var downgraded = false
        if (npr != null && npr > 0.60f && o > 0.80f) {
            if (tier == Tier.HIGH) { tier = Tier.MEDIUM; downgraded = true }
            else if (tier == Tier.MEDIUM) { tier = Tier.UNCERTAIN; downgraded = true }
            evidence += EvidenceItem("重采样痕迹", "NPR ${fmt(npr)}，更像相机优化或二次保存，不像原生生成", false)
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

        val label = when (verdict) {
            Verdict.AI -> when {
                hotspot >= 0.5f -> SubLabel.INPAINT
                npr != null && npr <= 0.35f && o >= PRIMARY_PURE_GEN -> SubLabel.PURE_GEN
                npr != null && npr >= 0.50f -> SubLabel.EDITED
                else -> SubLabel.UNKNOWN
            }
            Verdict.NOT_FOUND -> SubLabel.NONE
            Verdict.UNCERTAIN -> SubLabel.UNKNOWN
        }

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
                "相机优化特征",
                "DINOv2 ${fmt(d)}" + if (d >= HARD_TH) "（命中）" else "（未命中）",
                d >= HARD_TH
            )
        }
        if (supportScores.isNotEmpty()) {
            evidence += EvidenceItem(
                "跨域一致",
                "佐证 ${k}/${supportScores.size} 同向（LPX/Mesmer/NYUAD/Nahrawy）",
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
        if (hotspot > 0f) {
            evidence += EvidenceItem("局部异常", "分块热点集中度 ${fmt(hotspot)}", hotspot >= 0.5f)
        }

        val detail = buildString {
            append("主判据 ")
            append(fmt(o))
            if (supportScores.isNotEmpty()) { append(" · 佐证 "); append(k); append(" 同向") }
            if (d != null && d >= HARD_TH) append(" · DINOv2 命中")
            if (downgraded) append(" · 已降级")
        }

        return Decision(verdict, tier, label, evidence, outputs.mapValues { it.value.aiProb }, detail)
    }

    private fun fallbackLpx(
        lpx: Float,
        supports: List<Pair<String, Float>>,
        npr: Float?,
        evidence: MutableList<EvidenceItem>,
        outputs: Map<String, ModelOutput>,
    ): Decision {
        val k = supports.count { (id, p) -> p >= supportThreshold(id) }
        val tier = when {
            lpx >= 0.85f && k >= 1 -> Tier.HIGH
            lpx >= 0.80f && k >= 2 -> Tier.HIGH
            lpx >= 0.70f && k >= 1 -> Tier.MEDIUM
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
        return Decision(verdict, tier, if (verdict == Verdict.AI) SubLabel.UNKNOWN else SubLabel.NONE,
            evidence, outputs.mapValues { it.value.aiProb }, "降级判定 · LPX ${fmt(lpx)}")
    }

    private fun fmt(v: Float) = String.format("%.2f", v)
}
