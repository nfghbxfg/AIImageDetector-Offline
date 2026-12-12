package com.aidetector.offline.core

import kotlin.math.max

/**
 * 组合共识（纯逻辑，可单测）。
 *
 * 旧实现的问题：把 AUC≈0.5 甚至 <0.5 的模型（resnet50 0.499、capcheck 0.421、
 * community_vits384 0.406、ateeqq 0.481、univfd 0.446）当成正向投票，
 * 只有 umm 做了翻转，consensus 会被系统性带偏。
 *
 * 现在按模型元数据投票：
 *  - flip：AUC<0.5 的反向模型，先做 1-p 归一化（已在 ScanEngine 完成）
 *  - vote=false：AUC≈0.5 无信息量或恒定高分的模型，只展示不投票
 *  - weight：按 AUC 边际 (auc-0.5) 加权，弱模型权重自然趋近 0
 */
object Consensus {

    /** 有效权重：翻转后的 AUC 0.5 -> 0，0.75 -> 1 */
    fun weight(auc: Double): Float {
        if (auc.isNaN()) return 0f
        val a = max(auc, 1.0 - auc)
        return ((a - 0.50) * 4.0).coerceIn(0.0, 1.0).toFloat()
    }

    /**
     * 反向模型归一化：只翻转 AI 方向分，**保留原始 probs**。
     * 多类模型（AI/Deepfake/Real）的分量归因依赖 probs 的原始索引，压扁成 2 类会破坏它。
     */
    fun orient(spec: ModelSpec, out: ModelOutput): ModelOutput {
        if (!spec.flip || !out.ok) return out
        return out.copy(aiProb = (1f - out.aiProb).coerceIn(0f, 1f), flipped = true)
    }

    fun usable(specs: List<ModelSpec>, outputs: Map<String, ModelOutput>): List<Pair<ModelSpec, Float>> =
        specs.mapNotNull { s ->
            if (!s.vote) return@mapNotNull null
            val o = outputs[s.id]?.takeIf { it.ok } ?: return@mapNotNull null
            val w = weight(s.auc)
            if (w <= 0f) return@mapNotNull null
            s to o.aiProb
        }

    data class Result(
        val verdict: Verdict,
        val tier: Tier,
        val center: Float,
        val positive: Int,
        val total: Int,
        val note: String,
    )

    /**
     * 加权中心分 + 加权同向比例。
     * 两个模型时用加权均值，三个及以上用加权中位数（对单个异常值更稳）。
     */
    fun decide(entries: List<Pair<ModelSpec, Float>>): Result {
        if (entries.isEmpty()) {
            return Result(Verdict.UNCERTAIN, Tier.UNCERTAIN, 0f, 0, 0, "无可投票模型")
        }
        val totalW = entries.sumOf { weight(it.first.auc).toDouble() }.toFloat().coerceAtLeast(1e-6f)
        val center = entries.sumOf { (s, p) -> (weight(s.auc) * p).toDouble() }.toFloat() / totalW
        val posW = entries.filter { it.second >= 0.5f }.sumOf { weight(it.first.auc).toDouble() }.toFloat()
        val ratio = posW / totalW
        val pos = entries.count { it.second >= 0.5f }

        // 有效权重 >=0.20 才算"能独立说话的模型"（AUC 约 0.55）
        val strong = entries.filter { weight(it.first.auc) >= 0.20f }
        var note = ""
        val tier = if (strong.size >= 2) {
            when {
                center >= 0.70f && ratio >= 0.60f -> Tier.MEDIUM
                center <= 0.30f && ratio <= 0.40f -> Tier.LOW
                else -> Tier.UNCERTAIN
            }
        } else {
            // 只有一个可用模型：要求极端分数，避免单模型的中等分被包装成结论
            note = "有效模型不足 2 个，需分数 ≥0.82 才给结论"
            when {
                center >= 0.82f -> Tier.MEDIUM
                center <= 0.18f -> Tier.LOW
                else -> Tier.UNCERTAIN
            }
        }
        val finalTier = tier
        val v2 = when (finalTier) {
            Tier.MEDIUM -> Verdict.AI
            Tier.LOW -> Verdict.NOT_FOUND
            else -> Verdict.UNCERTAIN
        }
        return Result(v2, finalTier, center, pos, entries.size, note)
    }
}
