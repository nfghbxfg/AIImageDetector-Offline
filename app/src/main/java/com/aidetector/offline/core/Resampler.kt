package com.aidetector.offline.core

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Pillow 兼容的重采样（BICUBIC / LANCZOS3）。
 *
 * Mesmer 的 5 个视图由 Pillow 生成：cap 1024 用 LANCZOS，其余 resize 用 BICUBIC。
 * 旧实现用双线性，缩放核不同会让 logit 偏移，进而影响阈值判定与热力图。
 * 这里按 Pillow 的坐标映射与核函数实现（separable 两遍），保证与官方一致。
 */
object Resampler {

    enum class Filter(val support: Double) { BILINEAR(1.0), BICUBIC(2.0), LANCZOS(3.0) }

    /** Pillow 的 bilinear（三角形核，support 1） */
    private fun triangle(x0: Double): Double {
        val x = kotlin.math.abs(x0)
        return if (x < 1.0) 1.0 - x else 0.0
    }

    /** Pillow 的 bicubic_filter（a = -0.5） */
    private fun bicubic(x0: Double): Double {
        val x = abs(x0)
        if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0
        if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5
        return 0.0
    }

    private fun sinc(x0: Double): Double {
        val x = abs(x0)
        if (x < 1e-8) return 1.0
        val px = Math.PI * x
        return sin(px) / px
    }

    /** Pillow 的 lanczos_filter（a = 3） */
    private fun lanczos(x: Double): Double {
        val ax = abs(x)
        if (ax < 1e-8) return 1.0
        if (ax >= 3.0) return 0.0
        val px = Math.PI * ax
        return (sin(px) / px) * (sin(px / 3.0) / (px / 3.0))
    }

    private fun kernel(filter: Filter, x: Double): Double = when (filter) {
        Filter.BILINEAR -> triangle(x)
        Filter.BICUBIC -> bicubic(x)
        Filter.LANCZOS -> lanczos(x)
    }

    private class Coeffs(val start: IntArray, val weights: Array<DoubleArray>)

    /** 与 Pillow precompute_coeffs 一致：center=(i+0.5)*scale，filterscale=max(1,scale) */
    private fun coeffs(srcSize: Int, dstSize: Int, filter: Filter): Coeffs {
        if (srcSize == dstSize) {
            return Coeffs(IntArray(dstSize) { it }, Array(dstSize) { doubleArrayOf(1.0) })
        }
        val scale = srcSize.toDouble() / dstSize
        val filterscale = max(1.0, scale)
        val support = filter.support * filterscale
        val start = IntArray(dstSize)
        val weights = Array(dstSize) { DoubleArray(0) }
        for (i in 0 until dstSize) {
            val center = (i + 0.5) * scale
            var xmin = (center - support + 0.5).toInt()
            if (xmin < 0) xmin = 0
            var xmax = (center + support + 0.5).toInt()
            if (xmax > srcSize) xmax = srcSize
            val n = max(1, xmax - xmin)
            val k = DoubleArray(n)
            var sum = 0.0
            for (j in 0 until n) {
                val w = kernel(filter, (j + xmin - center + 0.5) / filterscale)
                k[j] = w
                sum += w
            }
            if (sum != 0.0) for (j in 0 until n) k[j] /= sum
            start[i] = xmin
            weights[i] = k
        }
        return Coeffs(start, weights)
    }

    private fun clamp8(v: Double): Int = if (v <= 0.0) 0 else if (v >= 255.0) 255 else v.roundToInt()

    /**
     * @param src ARGB packed IntArray（R 在 16-23 位）
     */
    fun resize(src: IntArray, w: Int, h: Int, nw: Int, nh: Int, filter: Filter = Filter.BICUBIC): IntArray {
        require(w > 0 && h > 0 && nw > 0 && nh > 0) { "尺寸非法" }
        if (w == nw && h == nh) return src.copyOf()

        // 水平：w -> nw，行数不变
        val cx = coeffs(w, nw, filter)
        val tmp = IntArray(nw * h)
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until nw) {
                val st = cx.start[x]; val ks = cx.weights[x]
                var r = 0.0; var g = 0.0; var b = 0.0
                for (j in ks.indices) {
                    val p = src[row + st + j]
                    val k = ks[j]
                    r += ((p shr 16) and 0xFF) * k
                    g += ((p shr 8) and 0xFF) * k
                    b += (p and 0xFF) * k
                }
                tmp[y * nw + x] = (clamp8(r) shl 16) or (clamp8(g) shl 8) or clamp8(b)
            }
        }
        // 垂直：h -> nh
        val cy = coeffs(h, nh, filter)
        val out = IntArray(nw * nh)
        for (y in 0 until nh) {
            val st = cy.start[y]; val ks = cy.weights[y]
            for (x in 0 until nw) {
                var r = 0.0; var g = 0.0; var b = 0.0
                for (j in ks.indices) {
                    val p = tmp[(st + j) * nw + x]
                    val k = ks[j]
                    r += ((p shr 16) and 0xFF) * k
                    g += ((p shr 8) and 0xFF) * k
                    b += (p and 0xFF) * k
                }
                out[y * nw + x] = (clamp8(r) shl 16) or (clamp8(g) shl 8) or clamp8(b)
            }
        }
        return out
    }
}
