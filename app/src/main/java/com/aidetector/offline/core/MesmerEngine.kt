package com.aidetector.offline.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlinx.coroutines.async
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Mesmer AI Image Detector —— 双骨干五视图融合检测器。
 *
 * 组件（全部来自 WeReCooking 的 ONNX 量化版，CC-BY-NC-SA-4.0）：
 *   mesmer_pel      PE-Core-L14-336 + LoRA，8-bit，336px，5 视图
 *   mesmer_peg_a~d  PE-Core-G14-448，4-bit，448px，1 视图，四段串行
 *   mesmer_head     PE-G 线性头（mu|sd|w|b，fp32 LE，头在 ONNX 外计算）
 *
 * 融合：rank-normalise 两个 logit，0.6*PE-L + 0.4*PE-G，
 *       score >= 4.286 -> likely AI，>= 2.918 -> uncertain，否则 likely real。
 */
class MesmerEngine(private val ctx: Context) {

    data class Result(
        val score: Float,
        val pAi: Float,
        val verdict: String,
        val pelLogit: Float,
        val pegLogit: Float,
        val ms: Long,
        val loadMs: Long = 0,
        val error: String? = null,
    ) {
        val ok get() = error == null
        /** 映射到 App 的 0..1 置信度：0.5=不确定线，0.9=AI 线 */
        val aiProb get() = pAi
    }

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val reg: ModelRegistry by lazy { ModelRegistry(ctx).apply { load() } }
    private val sessions = java.util.concurrent.ConcurrentHashMap<String, OrtSession>()
    private var refPel: DoubleArray? = null
    private var refPeg: DoubleArray? = null
    private var thresholds: Pair<Double, Double>? = null   // (uncertain, ai)
    private var head: Head? = null

    private data class Head(
        val mu: FloatArray, val sd: FloatArray, val w: FloatArray, val b: Float,
    )

    // ---- 性能配置（按设备核数动态决定）----
    private val cores get() = Runtime.getRuntime().availableProcessors()
    /** 串行阶段的算子线程数 */
    private val heavyIntra get() = (cores / 2).coerceIn(2, 6)
    /** 核数足够时，PE-G b/c/d 三段并行（各 2 线程） */
    private val bcdParallel get() = cores >= 6
    private val bcdIntra get() = if (bcdParallel) 2 else heavyIntra

    companion object {
        private const val ID_PEL = "mesmer_pel"
        private const val ID_A = "mesmer_peg_a"
        private const val ID_B = "mesmer_peg_b"
        private const val ID_C = "mesmer_peg_c"
        private const val ID_D = "mesmer_peg_d"
        private const val ID_HEAD = "mesmer_head"
        private val COMPONENTS = listOf(ID_PEL, ID_A, ID_B, ID_C, ID_D, ID_HEAD)
        private const val W_PEL = 0.6
        private const val W_PEG = 0.4
    }

    /** 全部组件是否就绪 */
    fun isReady(): Boolean {
        val dir = ModelRegistry.modelsDir(ctx)
        return COMPONENTS.all { id ->
            val spec = ModelRegistry(ctx).get(id) ?: return false
            File(dir, spec.file).let { it.exists() && it.length() > 1024 }
        }
    }

    fun pendingComponents(): List<String> {
        val dir = ModelRegistry.modelsDir(ctx)
        return COMPONENTS.filter { id ->
            val spec = reg.get(id) ?: return@filter true
            !File(dir, spec.file).let { it.exists() && it.length() > 1024 }
        }
    }

    private fun loadSession(id: String, intraOp: Int = heavyIntra): OrtSession {
        sessions[id]?.let { return it }
        return try {
            val spec = reg.get(id) ?: throw IllegalStateException("清单缺少 $id")
            val f = File(ModelRegistry.modelsDir(ctx), spec.file)
            if (!f.exists()) throw IllegalStateException("缺少文件 ${spec.file}")
            val s = env.createSession(f.absolutePath, OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(intraOp)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            })
            sessions[id] = s
            s
        } catch (t: Throwable) {
            throw IllegalStateException("加载 $id 失败：${t.message}", t)
        }
    }

    private fun sessionOptions(): OrtSession.SessionOptions =
        OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(heavyIntra)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }

    /** 并行加载全部 ONNX 会话（磁盘读 + 图优化并行），missing 为空则跳过 */
    @Synchronized
    private fun ensureSessions() {
        val missing = listOf(ID_PEL, ID_A, ID_B, ID_C, ID_D).filter { !sessions.containsKey(it) }
        if (missing.isEmpty()) return
        val errs = HashMap<String, Throwable>()
        val threads = missing.map { id ->
            val intra = if (id in listOf(ID_B, ID_C, ID_D)) bcdIntra else heavyIntra
            Thread {
                try { loadSession(id, intra) } catch (t: Throwable) { synchronized(errs) { errs[id] = t } }
            }.apply { start() }
        }
        threads.forEach { it.join() }
        if (errs.isNotEmpty()) throw errs.values.first()
    }

    /** 读取内置 fusion.json / policy.json */
    private fun ensureMeta() {
        if (refPel == null) {
            val f = org.json.JSONObject(ctx.assets.open("fusion.json").bufferedReader().use { it.readText() })
            val ref = f.getJSONObject("reference")
            val n = ref.getInt("n")
            fun arr(key: String) = DoubleArray(n) { ref.getJSONArray(key).getDouble(it) }
            // fusion.json 里 reference 的键是 pel / peg，不是组件 id
            refPel = arr("pel")
            refPeg = arr("peg")
        }
        if (thresholds == null) {
            val p = org.json.JSONObject(ctx.assets.open("policy.json").bufferedReader().use { it.readText() })
            val th = p.getJSONObject("thresholds")
            thresholds = th.getDouble("uncertain_at_or_above") to th.getDouble("likely_ai_at_or_above")
        }
        if (head == null) {
            val spec = reg.get(ID_HEAD) ?: throw IllegalStateException("清单缺少头文件")
            val f = File(ModelRegistry.modelsDir(ctx), spec.file)
            val buf = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
            val dims = intArrayOf(1536, 1536, 1536, 1536, 1536, 1536, 1280)
            val total = dims.sum()
            fun take(n: Int) = FloatArray(n) { buf.float }
            val mu = take(total); val sd = take(total); val w = take(total); val b = buf.float
            head = Head(mu, sd, w, b)
        }
    }

    /** 主入口：从 Bitmap 生成视图并推理 */
    @Synchronized
    fun predict(src: Bitmap): Result {
        val t0 = System.currentTimeMillis()
        return try {
            val tLoad0 = System.currentTimeMillis()
            ensureSessions()
            val loadMs = System.currentTimeMillis() - tLoad0
            ensureMeta()
            val img = rgbPixels(src)
            val pegView = resizeShortThenCrop(img, 448)
            val pelSrc = capLongSide(img, 1024)
            val pelViews = arrayOf(
                resizeShortThenCrop(pelSrc, 336),
                nativeCentre(pelSrc, 336),
                spreadCrop(pelSrc, 336, 0.0f),
                spreadCrop(pelSrc, 336, 0.25f),
                spreadCrop(pelSrc, 336, 1.0f),
            )
            val pelLogit = scorePel(pelViews)
            val pegLogit = scorePeg(pegView)
            val zp = rankNormalise(pelLogit.toDouble(), refPel!!)
            val zg = rankNormalise(pegLogit.toDouble(), refPeg!!)
            val score = ((W_PEL * zp + W_PEG * zg) / (W_PEL + W_PEG)).toFloat()
            val (tUnc, tAi) = thresholds!!
            val verdict = when {
                score >= tAi -> "likely_ai"
                score >= tUnc -> "uncertain"
                else -> "likely_real"
            }
            // policy.display: 0.5 在不确定线，0.9 在 AI 线（仅展示用，非校准概率）
            val x = (ln(9.0) * (score - tUnc) / (tAi - tUnc)).coerceIn(-60.0, 60.0)
            val p = (1.0 / (1.0 + exp(-x))).toFloat()
            Result(score, p, verdict, pelLogit, pegLogit, System.currentTimeMillis() - t0, loadMs)
        } catch (t: Throwable) {
            Result(0f, 0f, "error", 0f, 0f, System.currentTimeMillis() - t0, 0, t.message ?: "Mesmer 推理失败")
        }
        // 会话保留（连续检测免重复加载）；由 ScanEngine 在切换到其他模式时释放
    }

    // ---------------------------------------------------------------- 图像视图

    private data class Img(val data: IntArray, val w: Int, val h: Int)

    /** Bitmap -> ARGB IntArray（Android Color 约定：R 在 16-23 位），EXIF 已由上游处理 */
    private fun rgbPixels(bmp: Bitmap): Img {
        val w = bmp.width; val h = bmp.height
        val px = IntArray(w * h)
        bmp.getPixels(px, 0, w, 0, 0, w, h)
        return Img(px, w, h)
    }

    private fun capLongSide(src: Img, maxSide: Int): Img {
        if (maxSide <= 0 || max(src.w, src.h) <= maxSide) return src
        val k = maxSide.toFloat() / max(src.w, src.h)
        val nw: Int; val nh: Int
        if (src.w >= src.h) { nw = maxSide; nh = max(1, (src.h * k).roundToInt()) }
        else { nw = max(1, (src.w * k).roundToInt()); nh = maxSide }
        return Img(resizeBilinear(src.data, src.w, src.h, nw, nh), nw, nh)
    }

    /** 短边 -> S，中心 SxS 裁剪 */
    private fun resizeShortThenCrop(src: Img, S: Int): IntArray {
        val s = S.toFloat() / min(src.w, src.h)
        val nw = max(S, (src.w * s).roundToInt())
        val nh = max(S, (src.h * s).roundToInt())
        val scaled = Img(resizeBilinear(src.data, src.w, src.h, nw, nh), nw, nh)
        return cropSquare(scaled, S, (nw - S) / 2, (nh - S) / 2)
    }

    /** 原生像素中心裁剪；短边不足 S 时先放大 */
    private fun nativeCentre(src: Img, S: Int): IntArray {
        val base = upscaleShort(src, S)
        return cropSquare(base, S, (base.w - S) / 2, (base.h - S) / 2)
    }

    /** 长轴方向 t=0/0.25/1 的原生裁剪 */
    private fun spreadCrop(src: Img, S: Int, t: Float): IntArray {
        val base = upscaleShort(src, S)
        val x: Int; val y: Int
        if (base.w >= base.h) { x = (t * (base.w - S)).roundToInt(); y = (base.h - S) / 2 }
        else { x = (base.w - S) / 2; y = (t * (base.h - S)).roundToInt() }
        return cropSquare(base, S, x, y)
    }

    private fun upscaleShort(src: Img, S: Int): Img {
        if (min(src.w, src.h) >= S) return src
        val s = S.toFloat() / min(src.w, src.h)
        val nw = max(S, (src.w * s).roundToInt())
        val nh = max(S, (src.h * s).roundToInt())
        return Img(resizeBilinear(src.data, src.w, src.h, nw, nh), nw, nh)
    }

    private fun cropSquare(src: Img, S: Int, x0: Int, y0: Int): IntArray {
        val out = IntArray(S * S)
        for (y in 0 until S) {
            System.arraycopy(src.data, (y0 + y) * src.w + x0, out, y * S, S)
        }
        return out
    }

    /** 双线性缩放（官方为 Pillow bicubic，此处为近似实现） */
    private fun resizeBilinear(src: IntArray, w: Int, h: Int, nw: Int, nh: Int): IntArray {
        val out = IntArray(nw * nh)
        val sx = w.toFloat() / nw; val sy = h.toFloat() / nh
        for (y in 0 until nh) {
            val fy = (y + 0.5f) * sy - 0.5f
            val y0 = fy.toInt().coerceIn(0, h - 1); val y1 = min(h - 1, y0 + 1); val wy = (fy - y0).coerceIn(0f, 1f)
            val row0 = y0 * w; val row1 = y1 * w
            for (x in 0 until nw) {
                val fx = (x + 0.5f) * sx - 0.5f
                val x0 = fx.toInt().coerceIn(0, w - 1); val x1 = min(w - 1, x0 + 1); val wx = (fx - x0).coerceIn(0f, 1f)
                val a = lerpRgb(src[row0 + x0], src[row0 + x1], wx)
                val b = lerpRgb(src[row1 + x0], src[row1 + x1], wx)
                out[y * nw + x] = lerpRgb(a, b, wy)
            }
        }
        return out
    }

    private fun lerpRgb(a: Int, b: Int, t: Float): Int {
        fun ch(v: Int, sh: Int) = (v shr sh) and 0xFF
        fun mix(sa: Int, sb: Int) = (sa + (sb - sa) * t).roundToInt().coerceIn(0, 255)
        return (mix(ch(a, 16), ch(b, 16)) shl 16) or
                (mix(ch(a, 8), ch(b, 8)) shl 8) or mix(ch(a, 0), ch(b, 0))
    }

    /** packed ARGB -> NCHW float，通道序 RGB，(x/255-0.5)/0.5 */
    private fun toTensor(view: IntArray, S: Int): FloatArray {
        val plane = S * S
        val out = FloatArray(3 * plane)
        for (i in 0 until plane) {
            val p = view[i]
            out[i] = (((p shr 16) and 0xFF) / 255f - 0.5f) / 0.5f
            out[plane + i] = (((p shr 8) and 0xFF) / 255f - 0.5f) / 0.5f
            out[2 * plane + i] = ((p and 0xFF) / 255f - 0.5f) / 0.5f
        }
        return out
    }

    // ---------------------------------------------------------------- 成员推理

    /** PE-L：5 个 336 视图一次批量推理，取 logit 平均 */
    private fun scorePel(views: Array<IntArray>): Float {
        val session = loadSession(ID_PEL)
        val n = views.size
        val plane = 3 * 336 * 336
        val data = FloatArray(n * plane)
        for ((i, v) in views.withIndex()) {
            System.arraycopy(toTensor(v, 336), 0, data, i * plane, plane)
        }
        return OnnxTensor.createTensor(env, FloatBuffer.wrap(data), longArrayOf(n.toLong(), 3, 336, 336)).use { t ->
            session.run(mapOf("pixels" to t)).use { res ->
                val raw = flattenN(res.get(0).value)
                if (raw.size != n) throw IllegalStateException("PE-L 输出数量异常：${raw.size}/${n}")
                raw.sum() / n
            }
        }
    }

    /** PE-G：a -> x，b/c/d 串行，再算头 */
    private fun scorePeg(view: IntArray): Float {
        val a = loadSession(ID_A); val b = loadSession(ID_B)
        val c = loadSession(ID_C); val d = loadSession(ID_D)
        val data = toTensor(view, 448)
        val tokens = OnnxTensor.createTensor(env, FloatBuffer.wrap(data), longArrayOf(1, 3, 448, 448)).use { p ->
            a.run(mapOf("pixels" to p)).use { ra ->
                flattenN(ra.get(0).value).also {
                    if (it.size != 1024 * 1536) throw IllegalStateException("PE-G x 尺寸异常：${it.size}")
                }
            }
        }
        return OnnxTensor.createTensor(env, FloatBuffer.wrap(tokens), longArrayOf(1, 1024, 1536)).use { xt ->
            // b/c/d 都只依赖 x，可三路并行；b/c 的第 1 输出才是统计 s25/s38
            if (bcdParallel) {
                kotlinx.coroutines.runBlocking {
                    val f25 = async(kotlinx.coroutines.Dispatchers.Default) {
                        b.run(mapOf("x" to xt)).use { rb -> flattenN(rb.get(1).value) }
                    }
                    val f38 = async(kotlinx.coroutines.Dispatchers.Default) {
                        c.run(mapOf("x" to xt)).use { rc -> flattenN(rc.get(1).value) }
                    }
                    val fd = async(kotlinx.coroutines.Dispatchers.Default) {
                        d.run(mapOf("x" to xt)).use { rd ->
                            Pair(flattenN(rd.get(0).value), flattenN(rd.get(1).value))
                        }
                    }
                    val s25 = f25.await(); val s38 = f38.await(); val tail = fd.await()
                    pegLogit(s25, s38, tail.first, tail.second)
                }
            } else {
                val s25 = b.run(mapOf("x" to xt)).use { rb -> flattenN(rb.get(1).value) }
                val s38 = c.run(mapOf("x" to xt)).use { rc -> flattenN(rc.get(1).value) }
                val tail = d.run(mapOf("x" to xt)).use { rd ->
                    Pair(flattenN(rd.get(0).value), flattenN(rd.get(1).value))
                }
                pegLogit(s25, s38, tail.first, tail.second)
            }
        }
    }

    /** 头：fp16 round + 按 dims 分块 L2 归一 + 标准化 + 线性 */
    private fun pegLogit(s25: FloatArray, s38: FloatArray, s50: FloatArray, pooled: FloatArray): Float {
        // 顺序：[s25(3072), s38(3072), s50(3072), pooled(1280)] -> 7 块 = [1536]*6 + [1280]
        val joined = FloatArray(s25.size + s38.size + s50.size + pooled.size)
        System.arraycopy(s25, 0, joined, 0, s25.size)
        System.arraycopy(s38, 0, joined, s25.size, s38.size)
        System.arraycopy(s50, 0, joined, s25.size + s38.size, s50.size)
        System.arraycopy(pooled, 0, joined, s25.size + s38.size + s50.size, pooled.size)
        val dims = intArrayOf(1536, 1536, 1536, 1536, 1536, 1536, 1280)
        val h = head!!
        val x = FloatArray(joined.size)
        var off = 0
        for (d in dims) {
            var norm = 0.0
            for (i in 0 until d) {
                val v = roundFp16(joined[off + i].coerceIn(-65504f, 65504f))
                x[off + i] = v
                norm += v.toDouble() * v
            }
            val inv = 1.0 / sqrt(norm).coerceAtLeast(1e-12)
            for (i in 0 until d) x[off + i] = (x[off + i] * inv).toFloat()
            off += d
        }
        if (x.size != h.w.size) {
            throw IllegalStateException("PE-G 头维度不符：特征 ${x.size} vs 权重 ${h.w.size}")
        }
        var dot = h.b.toDouble()
        for (i in x.indices) dot += ((x[i] - h.mu[i]) / h.sd[i]) * h.w[i]
        return dot.toFloat()
    }

    /** 正确地把 fp32 舍入到 fp16 精度再转回 fp32（库中没有 fp16 类型时的位级实现） */
    private fun roundFp16(v: Float): Float {
        if (v.isNaN()) return 0f
        if (v >= 65504f) return 65504f
        if (v <= -65504f) return -65504f
        val bits = java.lang.Float.floatToRawIntBits(v)
        val sign = (bits ushr 16) and 0x8000
        val e = ((bits ushr 23) and 0xFF) - 127 + 15
        val mant = bits and 0x7FFFFF
        val hb = when {
            e <= 0 -> {
                if (e < -10) sign
                else {
                    val m = (mant or 0x800000) ushr (14 - e)
                    sign or ((m + 0x1000) ushr 13)
                }
            }
            e >= 31 -> sign or 0x7C00
            else -> {
                val m = mant ushr 13
                val r = mant and 0x1FFF
                val rounded = if (r > 0x1000 || (r == 0x1000 && (m and 1) == 1)) m + 1 else m
                if (rounded == 0x400) sign or ((e + 1) shl 10) else sign or (e shl 10) or rounded
            }
        }
        // fp16 位 -> fp32 位
        val hs = (hb and 0x8000) shl 16
        val he = (hb shr 10) and 0x1F
        val hm = hb and 0x3FF
        val fb = when {
            he == 0 -> if (hm == 0) hs else {
                var m = hm; var ex = -1
                while (m < 0x400) { m = m shl 1; ex-- }
                hs or ((ex + 127) shl 23) or ((m - 0x400) shl 13)
            }
            he == 31 -> hs or 0x7F800000.toInt() or (hm shl 13)
            else -> hs or ((he - 15 + 127) shl 23) or (hm shl 13)
        }
        return java.lang.Float.intBitsToFloat(fb)
    }

    /** 任意嵌套 FloatArray 展平（两遍法，避免 ArrayList 装箱） */
    private fun flattenN(v: Any?): FloatArray {
        fun count(a: Any?): Int = when (a) {
            is FloatArray -> a.size
            is Array<*> -> a.sumOf { count(it) }
            else -> 0
        }
        fun fill(a: Any?, out: FloatArray, start: Int): Int {
            var pos = start
            when (a) {
                is FloatArray -> { System.arraycopy(a, 0, out, pos, a.size); pos += a.size }
                is Array<*> -> for (e in a) pos = fill(e, out, pos)
            }
            return pos
        }
        val out = FloatArray(count(v))
        fill(v, out, 0)
        return out
    }

    // ---------------------------------------------------------------- 融合

    /** rank-normalise：logit(u) + 1e-3 * (x - median)/IQR */
    private fun rankNormalise(value: Double, ref: DoubleArray): Double {
        var lo = 0; var hi = ref.size
        while (lo < hi) { val mid = (lo + hi) ushr 1; if (ref[mid] < value) lo = mid + 1 else hi = mid }
        val left = lo
        lo = 0; hi = ref.size
        while (lo < hi) { val mid = (lo + hi) ushr 1; if (ref[mid] <= value) lo = mid + 1 else hi = mid }
        val right = lo
        val n = ref.size
        var u = ((left + right) / 2.0 + 0.5) / (n + 1)
        u = u.coerceIn(0.5 / (n + 1), 1 - 0.5 / (n + 1))
        val median = ref[n / 2]
        val q1 = ref[n / 4]; val q3 = ref[n * 3 / 4]
        val iqr = max(q3 - q1, 1e-12)
        return ln(u / (1 - u)) + 1e-3 * (value - median) / iqr
    }

    // ---------------------------------------------------------------- 张量扁平化

    // ---------------------------------------------------------------- 局部热点（policy.heatmap，实验性）

    data class HeatmapResult(
        val tiles: List<TileScore>,      // 原图坐标
        val evidence: List<EvidenceItem>,
        val cropCount: Int,
        val hotCount: Int,
        val uncertainCount: Int,
    )

    /** PE-L 单窗口阈值（policy.heatmap.crop_thresholds，0.1% / 1% 误报线） */
    private var cropTh: Pair<Double, Double>? = null

    private fun ensureCropThresholds() {
        if (cropTh == null) {
            val p = org.json.JSONObject(ctx.assets.open("policy.json").bufferedReader().use { it.readText() })
            val c = p.getJSONObject("heatmap").getJSONObject("crop_thresholds")
            cropTh = c.getDouble("uncertain_at_or_above") to c.getDouble("likely_ai_at_or_above")
        }
    }

    /**
     * 局部热点：native 336 窗口滑过原图（cap 1024），重叠约 0.5，
     * 数量收敛到 [16, 64]，批量 32 推理；结果不影响整图分数与结论。
     */
    @Synchronized
    fun heatmap(src: Bitmap): HeatmapResult {
        ensureSessions()
        ensureMeta()
        ensureCropThresholds()
        val img = rgbPixels(src)
        val capped = capLongSide(img, 1024)
        val base = upscaleShort(capped, 336)          // 短边不足 336 时放大，保证窗口可取
        val S = 336
        // 网格：重叠约 0.5（步长 S/2），数量收敛到 [16, 64]，步长下限 24
        var stride = (S * 0.5f).roundToInt().coerceAtLeast(24)
        fun count(st: Int): Int {
            val nx = if (base.w <= S) 1
                     else (0..(base.w - S) step st).toList().let { it + listOf(base.w - S) }.distinct().size
            val ny = if (base.h <= S) 1
                     else (0..(base.h - S) step st).toList().let { it + listOf(base.h - S) }.distinct().size
            return nx * ny
        }
        var c = count(stride)
        var guard = 0
        while (c > 16 && guard++ < 100) { stride += 24; c = count(stride) }
        while (c < 16 && stride > 24 && guard++ < 100) { stride -= 24; c = count(stride) }
        val xs = if (base.w <= S) listOf(0)
                 else (0..(base.w - S) step stride).toList().let { it + listOf(base.w - S) }.distinct()
        val ys = if (base.h <= S) listOf(0)
                 else (0..(base.h - S) step stride).toList().let { it + listOf(base.h - S) }.distinct()
        val crops = ys.flatMap { y -> xs.map { x -> Triple(x, y, cropSquare(base, S, x, y)) } }

        // 批量推理（每批 32）
        val scores = FloatArray(crops.size)
        var done = 0
        val batch = 32
        val session = loadSession(ID_PEL)
        crops.chunked(batch).forEach { chunk ->
            val n = chunk.size
            val plane = 3 * S * S
            val data = FloatArray(n * plane)
            chunk.forEachIndexed { i, crop ->
                System.arraycopy(toTensor(crop.third, S), 0, data, i * plane, plane)
            }
            OnnxTensor.createTensor(env, FloatBuffer.wrap(data), longArrayOf(n.toLong(), 3, S.toLong(), S.toLong())).use { t ->
                session.run(mapOf("pixels" to t)).use { res ->
                    val raw = flattenN(res.get(0).value)
                    if (raw.size != n) throw IllegalStateException("热点输出数量异常：${raw.size}/${n}")
                    System.arraycopy(raw, 0, scores, done, n)
                    done += n
                }
            }
        }

        // 分类与证据
        val (tUnc, tAi) = cropTh!!
        val sx = img.w.toFloat() / capped.w
        val sy = img.h.toFloat() / capped.h
        val tiles = ArrayList<TileScore>(crops.size)
        var hot = 0; var unc = 0
        crops.forEachIndexed { i, (x, y, _) ->
            val sc = scores[i]
            if (sc >= tAi) hot++ else if (sc >= tUnc) unc++
            tiles += TileScore(
                android.graphics.Rect(
                    (x * sx).roundToInt(), (y * sy).roundToInt(),
                    ((x + S) * sx).roundToInt(), ((y + S) * sy).roundToInt()
                ),
                sc
            )
        }
        val evidence = mutableListOf<EvidenceItem>()
        evidence += EvidenceItem(
            "局部热点（实验性）",
            "${crops.size} 个窗口中 $hot 处疑似 AI、$unc 处处于不确定带；可疑区域已在图中用红框标出，不影响整图分数与结论",
            hot > 0
        )
        if (hot == 0) {
            evidence += EvidenceItem("无局部热点", "所有窗口都低于单窗口 AI 线（可能整图一致真实，或生成区域不在常见窗口内）", false)
        }
        return HeatmapResult(tiles, evidence, crops.size, hot, unc)
    }

    private fun fmt2(v: Float) = String.format("%.2f", v)

    fun releaseAll() {
        sessions.values.forEach { runCatching { it.close() } }
        sessions.clear()
        head = null
    }
}
