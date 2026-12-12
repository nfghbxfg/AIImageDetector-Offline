package com.aidetector.offline.core

import kotlin.math.ln
import kotlin.math.max

/**
 * 双成员融合的纯函数部分（与官方 fusion.json 的规则逐项对齐）。
 *
 * z = logit(u) + 1e-3 * (x - median) / IQR
 * u = (mid-rank + 0.5) / (n + 1)，clamp 到 [0.5/(n+1), 1-0.5/(n+1)]
 * median / IQR 按 numpy 的线性插值取，不能用整数下标近似。
 */
object Fusion {

    fun rankNormalise(value: Double, refSorted: DoubleArray): Double {
        if (refSorted.isEmpty()) return 0.0
        val left = lowerBound(refSorted, value)
        val right = upperBound(refSorted, value)
        val n = refSorted.size
        val u = (((left + right) / 2.0 + 0.5) / (n + 1))
            .coerceIn(0.5 / (n + 1), 1 - 0.5 / (n + 1))
        val median = percentile(refSorted, 50.0)
        val iqr = max(percentile(refSorted, 75.0) - percentile(refSorted, 25.0), 1e-12)
        return ln(u / (1 - u)) + 1e-3 * (value - median) / iqr
    }

    /** 排序数组上的第一个 >= value 的下标 */
    fun lowerBound(a: DoubleArray, value: Double): Int {
        var lo = 0; var hi = a.size
        while (lo < hi) { val mid = (lo + hi) ushr 1; if (a[mid] < value) lo = mid + 1 else hi = mid }
        return lo
    }

    /** 排序数组上的第一个 > value 的下标 */
    fun upperBound(a: DoubleArray, value: Double): Int {
        var lo = 0; var hi = a.size
        while (lo < hi) { val mid = (lo + hi) ushr 1; if (a[mid] <= value) lo = mid + 1 else hi = mid }
        return lo
    }

    /** numpy.percentile 默认线性插值（q 为 0..100） */
    fun percentile(sorted: DoubleArray, q: Double): Double {
        if (sorted.isEmpty()) return 0.0
        val pos = (sorted.size - 1) * q / 100.0
        val lo = pos.toInt().coerceIn(0, sorted.size - 1)
        val hi = (lo + 1).coerceAtMost(sorted.size - 1)
        val f = pos - lo
        return sorted[lo] * (1 - f) + sorted[hi] * f
    }

    /** 0.5 在不确定线、0.9 在 AI 线的展示分 */
    fun displayP(score: Double, tUnc: Double, tAi: Double): Double {
        val x = (ln(9.0) * (score - tUnc) / (tAi - tUnc)).coerceIn(-60.0, 60.0)
        return 1.0 / (1.0 + kotlin.math.exp(-x))
    }
}
