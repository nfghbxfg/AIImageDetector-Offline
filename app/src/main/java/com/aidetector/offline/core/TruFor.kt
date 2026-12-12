package com.aidetector.offline.core

import kotlin.math.exp
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * TruFor 输出解码（纯逻辑，可单测）。
 *
 * 官方 forward 顺序是 `pred, conf, det, npp`（test_docker/src/models/cmx/builder_np_conf.py:161）：
 *   pred [1,2,H,W]  像素级 logits，异常图 = softmax(dim=1)[1] → npz 的 `map`
 *   conf [1,1,H,W]  置信度 logits（sigmoid 后）              → npz 的 `conf`
 *   det  [1,1]      整图篡改 logit，分数 = sigmoid(det)      → npz 的 `score`
 *   npp  [1,3,H,W]  Noiseprint++ 噪声指纹（3 通道相同）      → npz 的 `np++`
 * 对应官方 `trufor_test.py` 的 npz 字段：map / imgsize / score / conf / np++。
 *
 * 过去的实现把 res[0] 当 det、res[1] 当定位图，两者都错：det 变成 pred 左上角像素，
 * 定位图变成 conf，框画在"模型置信度"上。这里改为按形状识别，不依赖导出顺序。
 */
object TruFor {

    data class Decoded(
        val det: Float,
        val loc: FloatArray?,
        val locW: Int,
        val locH: Int,
        val note: String,
        /** 找到过 det 标量或异常图；否则说明输出结构与预期不符 */
        val usable: Boolean,
        /** conf 图（sigmoid 后）的均值；导出缺 conf 时为 null */
        val confMean: Float? = null,
        /** Noiseprint++ 指纹（通道 0，官方 3 通道由 tile 生成、内容相同） */
        val npp: FloatArray? = null,
        val nppW: Int = 0,
        val nppH: Int = 0,
    ) {
        val hasLoc get() = loc != null && locW > 0 && locH > 0
        val hasNpp get() = npp != null && nppW > 0 && nppH > 0
    }

    /** 一个 ONNX 输出：shape + 已展平数据 */
    data class Output(val shape: LongArray, val data: FloatArray) {
        val count: Long get() = shape.fold(1L) { a, b -> a * max(1L, b) }
    }

    private fun sigmoid(x: Float): Float {
        val v = x.toDouble().coerceIn(-60.0, 60.0)
        return (1.0 / (1.0 + exp(-v))).toFloat()
    }

    /**
     * 识别四类输出（按形状，不依赖导出顺序）：
     *  - 标量（1 个元素）              → det
     *  - 两通道特征图（通道维 = 2）     → pred，异常图 = softmax 通道 1
     *  - 单通道特征图                  → conf（sigmoid 后取均值；若缺失 pred 则兜底当异常图）
     *  - 三通道特征图                  → npp（Noiseprint++，取通道 0）
     */
    fun decode(outputs: List<Output>): Decoded {
        var detLogit: Float? = null
        var twoCh: FloatArray? = null
        var twoW = 0
        var twoH = 0
        var oneCh: FloatArray? = null
        var oneW = 0
        var oneH = 0
        var threeCh: FloatArray? = null
        var threeW = 0
        var threeH = 0
        var note = ""

        for (o in outputs) {
            val n = o.data.size
            if (n == 0) continue
            if (n == 1) {
                detLogit = o.data[0]
                continue
            }
            // 取最后两维作为图尺寸，通道维为倒数第三维
            val s = o.shape.filter { it > 0 }
            if (s.size >= 2) {
                val h = s[s.size - 2].toInt()
                val w = s[s.size - 1].toInt()
                if (h > 0 && w > 0 && h * w == n) {
                    if (oneCh == null) { oneCh = o.data; oneW = w; oneH = h }
                    continue
                }
                if (s.size >= 3) {
                    val c = s[s.size - 3].toInt()
                    if (c == 2 && h * w * 2 == n) {
                        if (twoCh == null) { twoCh = o.data; twoW = w; twoH = h }
                        continue
                    }
                    if (c == 3 && h * w * 3 == n) {
                        if (threeCh == null) { threeCh = o.data; threeW = w; threeH = h }
                        continue
                    }
                }
                if (h * w * 2 == n && twoCh == null) {
                    // 通道维被压平的导出（[1, 2*H*W]）
                    twoCh = o.data; twoW = w; twoH = h
                }
            } else if (n % 2 == 0) {
                // 退化为 [2, H*W]
                twoCh = o.data
                twoH = 1
                twoW = n / 2
            }
        }

        // det 缺失时用异常图的 99.5 分位兜底，至少给出方向而不是 0
        if (detLogit == null) {
            val src = twoCh ?: oneCh
            if (src != null) {
                val sorted = src.copyOf()
                sorted.sort()
                // 小图上 99.5 分位要能取到最大值，否则兜底分数会偏低
                val q = sorted[((sorted.size - 1) * 0.995f).roundToInt().coerceIn(0, sorted.size - 1)]
                detLogit = logitOf(q.coerceIn(1e-6f, 1f - 1e-6f))
                note = "det 缺失，用异常图高分位替代"
            }
        }

        val usable = detLogit != null || twoCh != null || oneCh != null
        val det = detLogit?.let { sigmoid(it) } ?: 0f

        // conf：存在 pred 时，单通道图就是 conf（官方 npz 的 conf 字段）
        val confMean: Float? = if (twoCh != null && oneCh != null) {
            var sum = 0.0
            for (v in oneCh) sum += sigmoid(v)
            (sum / oneCh.size).toFloat()
        } else null

        // npp：官方 forward 用 torch.tile(modal_x, (3,1,1)) 复制成 3 通道，内容相同，取通道 0
        val npp: FloatArray?
        val nppW: Int
        val nppH: Int
        if (threeCh != null && threeW > 0 && threeH > 0) {
            val plane = threeW * threeH
            npp = threeCh.copyOf(plane)
            nppW = threeW; nppH = threeH
        } else { npp = null; nppW = 0; nppH = 0 }

        // 异常图：2 通道取 softmax 后通道 1；单通道取 sigmoid（conf 缺 pred 时的兜底）
        val loc: FloatArray?
        val w: Int
        val h: Int
        if (twoCh != null) {
            val plane = twoW * twoH
            val out = FloatArray(plane)
            for (i in 0 until plane) {
                val a = twoCh[i]
                val b = twoCh[plane + i]
                val m = max(a, b)
                val ea = exp((a - m).toDouble())
                val eb = exp((b - m).toDouble())
                out[i] = (eb / (ea + eb)).toFloat()
            }
            loc = out; w = twoW; h = twoH
        } else if (oneCh != null) {
            loc = FloatArray(oneCh.size) { sigmoid(oneCh[it]) }
            w = oneW; h = oneH
        } else {
            loc = null; w = 0; h = 0
        }
        return Decoded(
            det.coerceIn(0f, 1f), loc, w, h, note, usable,
            confMean, npp, nppW, nppH,
        )
    }

    private fun logitOf(p: Float): Float = (p / (1f - p)).let { if (it <= 0f) -20f else kotlin.math.ln(it) }

    /** 网格框（纯数据，便于单测） */
    data class Box(val left: Int, val top: Int, val right: Int, val bottom: Int, val score: Float)

    /**
     * 异常图 -> 网格框。用**绝对阈值**而不是"峰值的百分比"：
     * 真实照片的异常图整体接近 0，按峰值比例取阈值必然会挑出 1 个框。
     *
     * @param floor 绝对下限（softmax 概率），低于它的格子不画
     * @param relPeak 相对峰值的比例，二者取大
     */
    fun boxes(
        loc: FloatArray, w: Int, h: Int,
        iw: Int, ih: Int,
        grid: Int = 16,
        floor: Float = 0.35f,
        relPeak: Float = 0.55f,
        maxBoxes: Int = 12,
    ): List<Box> {
        if (w <= 0 || h <= 0 || loc.size < w * h || iw <= 0 || ih <= 0) return emptyList()
        var peak = 0f
        for (v in loc) if (v.isFinite() && v > peak) peak = v
        if (peak < floor) return emptyList()
        val th = max(floor, peak * relPeak)
        val cw = max(1, w / grid)
        val ch = max(1, h / grid)
        val out = ArrayList<Box>()
        var gy = 0
        while (gy < h) {
            var gx = 0
            while (gx < w) {
                val x1 = minOf(gx + cw, w); val y1 = minOf(gy + ch, h)
                var sum = 0f; var n = 0
                for (y in gy until y1) {
                    val row = y * w
                    for (x in gx until x1) { sum += loc[row + x]; n++ }
                }
                val avg = if (n > 0) sum / n else 0f
                if (avg >= th) {
                    out += Box(
                        (gx.toLong() * iw / w).toInt(),
                        (gy.toLong() * ih / h).toInt(),
                        (x1.toLong() * iw / w).toInt(),
                        (y1.toLong() * ih / h).toInt(),
                        avg,
                    )
                }
                gx += cw
            }
            gy += ch
        }
        return out.sortedByDescending { it.score }.take(maxBoxes)
    }

    /** Noiseprint++ 指纹统计（官方 visualize 用通道 0 灰度图展示；这里产出取证摘要） */
    data class NppStats(
        val mean: Float,
        val peak: Float,
        val peakX: Int,     // 峰值在指纹图内的像素坐标
        val peakY: Int,
        /** 16×16 网格均值（0..1 归一化到峰值），按 y 外 x 内排列 */
        val grid: FloatArray,
    )

    fun nppStats(npp: FloatArray, w: Int, h: Int): NppStats? {
        if (w <= 0 || h <= 0 || npp.size < w * h) return null
        var sum = 0.0
        var peak = 0f
        var px = 0
        var py = 0
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                val v = npp[row + x]
                if (!v.isFinite()) continue
                sum += v
                if (v > peak) { peak = v; px = x; py = y }
            }
        }
        val mean = (sum / (w * h)).toFloat()
        // 段宽用 ceil：保证列/行数 <= 16，否则 w 不是 16 的倍数时会写出 256 格（曾复现越界崩溃）
        val cw = max(1, kotlin.math.ceil(w / 16.0).toInt())
        val ch = max(1, kotlin.math.ceil(h / 16.0).toInt())
        val grid = FloatArray(16 * 16)
        var gy = 0
        var gi = 0
        while (gy < h && gi < grid.size) {
            var gx = 0
            while (gx < w && gi < grid.size) {
                val x1 = minOf(gx + cw, w); val y1 = minOf(gy + ch, h)
                var s = 0f; var c = 0
                for (y in gy until y1) {
                    val row = y * w
                    for (x in gx until x1) { s += npp[row + x]; c++ }
                }
                grid[gi++] = if (c > 0) s / c else 0f
                gx += cw
            }
            gy += ch
        }
        // 归一化到峰值，便于跨图比较
        val norm = if (peak > 1e-6f) 1f / peak else 0f
        for (i in grid.indices) grid[i] *= norm
        return NppStats(mean, peak, px, py, grid)
    }
}
