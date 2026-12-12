package com.aidetector.offline.core

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * 六分类判定（纯逻辑，可单测）。
 *
 * 六类：完全生成 / AI 局部重绘 / AI 编辑 / 混合 / 未发现痕迹 / 类型未定。
 *
 * 设计约束（针对旧实现的三个缺陷）：
 *  1. 不再强依赖 NPR：NPR 是"需导入"的可选模型，旧逻辑在缺 NPR 时永远给不出"完全生成"。
 *  2. 局部重绘不再只看 hotspot：hotspot 用 z-score 时，整图全 AI（分块分数都高、方差小）
 *     会被算成"极不均匀"而误判成局部重绘。这里改为"局部高 + 整体不高"的组合判据。
 *  3. "混合"真正落地：分块分数呈双峰（一部分高、一部分低）时给 MIXED。
 */
object Classifier {

    /** 分块/热点统计，来自精细分析或 Mesmer 多视图 */
    data class Tiles(
        /** 分块中 >= 0.5 的比例（0..1） */
        val highRatio: Float,
        /** 分块中位数 */
        val median: Float,
        /** 分块最高值 */
        val maxScore: Float,
        /** 分块最低值 */
        val minScore: Float,
        /** 集中度 0..1：顶部均值相对中位数的抬升，已做尺度归一 */
        val hotspot: Float,
    ) {
        /** 分块几乎无差异且整体不高时，不能据此判断"局部" */
        val usable get() = maxScore > 0f && (maxScore - minScore >= 0.05f || maxScore >= 0.5f)
    }

    data class Signals(
        /** 主判据 openfake（或降级时的 LPX） */
        val primary: Float,
        /** 重采样分数 NPR，未安装为 null */
        val npr: Float? = null,
        /** TruFor det（拼接/修补），未跑为 null */
        val trufor: Float? = null,
        /** 取证：噪声一致性（越高越不一致） */
        val noiseInconsistency: Float? = null,
        /** 取证：JPEG 块效应 */
        val blockiness: Float? = null,
        /** 分块统计，STANDARD 模式通常为 null */
        val tiles: Tiles? = null,
        /** Mesmer 五视图 logit 极差（越大说明局部与整体越不一致），未跑为 null */
        val viewSpread: Float? = null,
    ) {
        /** 存在编辑/重采样痕迹：NPR、TruFor、块效应与噪声三者任一成立 */
        val editTrace: Boolean
            get() = (npr != null && npr >= 0.55f) ||
                    (trufor != null && trufor >= 0.60f) ||
                    ((noiseInconsistency ?: 0f) >= 0.65f && (blockiness ?: 0f) >= 0.45f)

        /** 局部生成痕迹：分块"少数高、多数低"，或五视图分歧大 */
        val localOnly: Boolean
            get() {
                val t = tiles
                if (t != null && t.usable) {
                    val sparse = t.highRatio in 0.05f..0.70f
                    val strong = t.maxScore >= 0.70f
                    val lift = t.hotspot >= 0.30f
                    if (sparse && strong && lift) return true
                }
                val vs = viewSpread
                return vs != null && vs >= 1.20f && primary in 0.30f..0.92f
            }

        /** 整图一致生成：分块几乎全部高，且分块中位数高 */
        val diffuseGen: Boolean
            get() {
                val t = tiles ?: return false
                return t.usable && t.highRatio >= 0.75f && t.median >= 0.55f
            }

        /** 分块双峰：高分组与低分组各占一部分，且最高分足够高 */
        val bimodal: Boolean
            get() {
                val t = tiles ?: return false
                if (!t.usable || t.maxScore < 0.75f) return false
                return Classifier.bimodality(t.highRatio) >= 0.5f && t.median >= 0.20f && t.median <= 0.80f
            }
    }

    /**
     * @param verdict 判定方向；只有 AI 方向才细分，其余给 NONE / UNKNOWN
     */
    fun classify(verdict: Verdict, s: Signals): SubLabel = when (verdict) {
        Verdict.NOT_FOUND -> SubLabel.NONE
        Verdict.UNCERTAIN -> SubLabel.UNKNOWN
        Verdict.AI -> classifyAi(s)
    }

    private fun classifyAi(s: Signals): SubLabel {
        val local = s.localOnly
        val diffuse = s.diffuseGen
        val edit = s.editTrace
        val nprLow = s.npr == null || s.npr <= 0.40f

        // 0) 分块双峰 + 编辑痕迹 -> 混合（生成与编辑并存）
        if (s.bimodal && edit) return SubLabel.MIXED

        // 1) 局部高、整体不高 -> 局部重绘
        if (local && !diffuse) {
            // 局部生成 + 强拼接/重采样痕迹 -> 混合（局部重绘后又做过编辑）
            return if (edit && s.npr != null && s.npr >= 0.70f) SubLabel.MIXED else SubLabel.INPAINT
        }

        // 2) 整图生成 + 编辑痕迹 -> 混合；整图生成且干净 -> 完全生成
        if (diffuse) {
            if (edit) return SubLabel.MIXED
            return SubLabel.PURE_GEN
        }

        // 3) 无分块信息时的兜底：主判据强度 + 痕迹
        if (edit) {
            // 主判据很强但伴随重采样/拼接 -> 生成后编辑
            if (s.primary >= 0.85f && !nprLow && (s.trufor ?: 0f) < 0.60f) return SubLabel.MIXED
            return SubLabel.EDITED
        }
        if (s.primary >= 0.80f && nprLow) return SubLabel.PURE_GEN
        if (s.primary in 0.50f..0.80f && s.trufor != null && s.trufor >= 0.45f) return SubLabel.EDITED
        return SubLabel.UNKNOWN
    }

    /**
     * 分块统计：集中度用"顶部均值 - 中位数"除以放大的离散度，
     * 分母设下限，避免整图全 AI（sd≈0）被放大成"极不均匀"。
     */
    fun tilesFrom(scores: List<Float>): Tiles? {
        if (scores.size < 3) return null
        val sorted = scores.sorted()
        val n = sorted.size
        // 偶数个时取中间两个的均值，否则双峰分布的中位数会落在高分侧
        val median = if (n % 2 == 1) sorted[n / 2] else (sorted[n / 2 - 1] + sorted[n / 2]) / 2f
        val mean = sorted.average().toFloat()
        val sd = kotlin.math.sqrt(sorted.sumOf { ((it - mean) * (it - mean)).toDouble() } / n).toFloat()
        val topN = max(1, (n * 0.1f).toInt().coerceAtLeast(1))
        val topMean = sorted.takeLast(topN).average().toFloat()
        val denom = max(0.20f, sd * 2f)
        val hotspot = ((topMean - median) / denom).coerceIn(0f, 1f)
        val highRatio = sorted.count { it >= 0.5f }.toFloat() / n
        val spread = sorted.last() - sorted.first()
        // 分块几乎没有差异时不认为"可用"，避免 0 方差导致的假信号
        val usable = spread >= 0.05f || median >= 0.5f
        return Tiles(
            highRatio = highRatio,
            median = median,
            maxScore = sorted.last(),
            minScore = sorted.first(),
            hotspot = if (usable) hotspot else 0f,
        )
    }

    /** 双峰程度 0..1：高分组恰好占一半附近时最大 */
    fun bimodality(highRatio: Float): Float = (1f - abs(2f * highRatio - 1f)).coerceIn(0f, 1f)

}
