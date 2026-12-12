package com.aidetector.offline.core

import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * 纯 CPU 取证特征（不依赖模型）：
 *  - hfRatio           高频能量占比（Laplacian 方差归一化）
 *  - noiseInconsistency 8×8 块噪声方差的离散度（编辑/合成会破坏一致性）
 *  - blockiness        8 像素网格边界梯度差（JPEG 二次压缩痕迹）
 *
 * 只作解释性证据，不参与判定。实测依据见 05 号文档：
 * fn_ratio AUC 0.791、nlc AUC 0.774，但 LOOCV 真实误报 4/7。
 */
object Forensic {

    data class Features(
        val hfRatio: Float,
        val noiseInconsistency: Float,
        val blockiness: Float,
    )

    fun analyze(src: Bitmap, maxSide: Int = 768): Features {
        val s = if (maxOf(src.width, src.height) > maxSide) {
            val k = maxSide.toFloat() / maxOf(src.width, src.height)
            Bitmap.createScaledBitmap(src, (src.width * k).toInt().coerceAtLeast(8),
                (src.height * k).toInt().coerceAtLeast(8), true)
        } else src
        val w = s.width; val h = s.height
        val px = IntArray(w * h)
        s.getPixels(px, 0, w, 0, 0, w, h)
        val g = FloatArray(w * h) { i ->
            val p = px[i]
            (0.299f * ((p shr 16) and 0xFF) + 0.587f * ((p shr 8) and 0xFF) + 0.114f * (p and 0xFF)) / 255f
        }
        if (s !== src) s.recycle()

        // 高频能量
        var lapSum = 0.0; var lapSq = 0.0; var cnt = 0
        for (y in 1 until h - 1) for (x in 1 until w - 1) {
            val i = y * w + x
            val v = 4 * g[i] - g[i - 1] - g[i + 1] - g[i - w] - g[i + w]
            lapSum += v; lapSq += v * v; cnt++
        }
        if (cnt == 0) return Features(0f, 0f, 0f)   // 极小图，避免除零 NaN
        val lapMean = lapSum / cnt
        val lapVar = (lapSq / cnt - lapMean * lapMean).toFloat()
        val hfRatio = (lapVar / 0.02f).coerceIn(0f, 1f)

        // 8×8 块噪声离散度
        val blockVars = ArrayList<Float>()
        var by = 0
        while (by + 8 <= h) {
            var bx = 0
            while (bx + 8 <= w) {
                var sum = 0.0; var sq = 0.0
                for (y in by until by + 8) for (x in bx until bx + 8) {
                    val v = g[y * w + x]; sum += v; sq += v * v
                }
                val m = sum / 64.0
                blockVars += ((sq / 64.0 - m * m).toFloat()).coerceAtLeast(0f)
                bx += 8
            }
            by += 8
        }
        if (blockVars.isEmpty()) return Features(hfRatio, 0f, 0f)
        var bvSum = 0.0
        for (v in blockVars) bvSum += v.toDouble()
        val bvMean = (bvSum / blockVars.size).coerceAtLeast(1e-6)
        var bvSq = 0.0
        for (v in blockVars) { val d = v - bvMean; bvSq += d * d }
        val bvSd = sqrt(bvSq / blockVars.size)
        val noiseInconsistency = (bvSd / bvMean / 2.0).coerceIn(0.0, 1.0).toFloat()

        // 8 像素网格块效应
        var onGrid = 0.0; var offGrid = 0.0; var og = 0; var offg = 0
        for (y in 0 until h) for (x in 1 until w) {
            val d = abs(g[y * w + x] - g[y * w + x - 1])
            if (x % 8 == 0) { onGrid += d; og++ } else { offGrid += d; offg++ }
        }
        val blockiness = if (og == 0 || offg == 0) 0f
        else (((onGrid / og) / ((offGrid / offg) + 1e-6) - 1.0).coerceIn(0.0, 1.0)).toFloat()

        return Features(hfRatio, noiseInconsistency, blockiness)
    }

    fun describe(f: Features): List<EvidenceItem> = buildList {
        add(EvidenceItem("高频能量", "占比 ${fmt(f.hfRatio)}" + if (f.hfRatio > 0.7f) "（偏高，纹理密集或生成伪影）" else "（正常）", f.hfRatio > 0.7f))
        add(EvidenceItem("噪声一致性", "离散度 ${fmt(f.noiseInconsistency)}" + if (f.noiseInconsistency > 0.6f) "（局部不一致，疑编辑）" else "（一致）", f.noiseInconsistency > 0.6f))
        add(EvidenceItem("JPEG 块效应", "强度 ${fmt(f.blockiness)}" + if (f.blockiness > 0.5f) "（疑似二次压缩）" else "（不明显）", f.blockiness > 0.5f))
    }

    private fun fmt(v: Float) = String.format("%.2f", v)
}
