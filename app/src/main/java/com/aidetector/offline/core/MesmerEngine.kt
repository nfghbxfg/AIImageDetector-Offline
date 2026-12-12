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
import kotlinx.coroutines.runBlocking
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Mesmer AI Image Detector —— 双骨干五视图融合检测器。
 *
 * 组件（全部来自 WeReCooking 的 ONNX 量化版，CC-BY-NC-SA-4.0）：
 *   mesmer_pel      PE-Core-L14-336 + LoRA，8-bit，336px，5 视图
 *   mesmer_peg_a~d  PE-Core-G14-448，4-bit，448px，1 视图，四段串行
 *   mesmer_head     PE-G 线性头（mu|sd|w|b，fp32 LE，头在 ONNX 外计算）
 *
 * 与官方 inference.py 对齐的点：
 *  - 视图：A=短边缩放到 336（BICUBIC）+ 中心裁；Bc=原生中心裁；spread 0/0.25/1
 *  - PE-L 先把长边压到 1024（LANCZOS），PE-G 用未压缩原图
 *  - 融合：rank-normalise 两个 logit，0.6*PE-L + 0.4*PE-G
 *  - 头：clamp ±65000 -> fp16 -> 逐块 L2 -> 标准化 -> 线性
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
        /** 五个 PE-L 视图的 logit 极差，用于判断"局部与整体是否一致" */
        val viewSpread: Float = 0f,
        val viewLogits: FloatArray = FloatArray(0),
    ) {
        val ok get() = error == null
        /** 映射到 App 的 0..1 置信度：0.5=不确定线，0.9=AI 线 */
        val aiProb get() = pAi
    }

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val reg: ModelRegistry by lazy { ModelRegistry(ctx).apply { load() } }
    private val sessions = java.util.concurrent.ConcurrentHashMap<String, OrtSession>()

    @Volatile private var refPel: DoubleArray? = null
    @Volatile private var refPeg: DoubleArray? = null
    @Volatile private var thresholds: Pair<Double, Double>? = null
    @Volatile private var head: Head? = null
    @Volatile private var cropTh: Pair<Double, Double>? = null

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
        private const val S_PEL = 336
        private const val S_PEG = 448
        /** 官方 FP16_MAX：clip 到 ±65000 再舍入到 fp16（见 Fp16.CLAMP） */
        private const val CAP_PEL = 1024
        /** 热力图窗口上限（官方 64；手机上 64 次 PE-L 太慢，采样 32 仍覆盖全图） */
        private const val HEAT_MAX_CROPS = 32

        /** 供单元测试直接校验网格（不构造 Engine） */
        fun gridForTest(w: Int, h: Int, s: Int, minCrops: Int, maxCrops: Int, minStride: Int) =
            mesmerGrid(w, h, s, minCrops, maxCrops, minStride)

    }

    /** 全部组件是否就绪（用已加载的注册表；旧实现在这里新建了未 load 的实例，恒为 false） */
    fun isReady(): Boolean {
        val dir = ModelRegistry.modelsDir(ctx)
        return COMPONENTS.all { id ->
            val spec = reg.get(id) ?: return false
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

    /** 并行加载全部 ONNX 会话（磁盘读 + 图优化并行） */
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
        if (refPel == null || refPeg == null) {
            val f = org.json.JSONObject(ctx.assets.open("fusion.json").bufferedReader().use { it.readText() })
            val ref = f.getJSONObject("reference")
            val n = ref.getInt("n")
            fun arr(key: String) = DoubleArray(n) { ref.getJSONArray(key).getDouble(it) }
            refPel = arr("pel")
            refPeg = arr("peg")
        }
        if (thresholds == null) {
            val p = org.json.JSONObject(ctx.assets.open("policy.json").bufferedReader().use { it.readText() })
            val th = p.getJSONObject("thresholds")
            thresholds = th.getDouble("uncertain_at_or_above") to th.getDouble("likely_ai_at_or_above")
            val c = p.getJSONObject("heatmap").getJSONObject("crop_thresholds")
            cropTh = c.getDouble("uncertain_at_or_above") to c.getDouble("likely_ai_at_or_above")
        }
        if (head == null) {
            val spec = reg.get(ID_HEAD) ?: throw IllegalStateException("清单缺少头文件")
            val f = File(ModelRegistry.modelsDir(ctx), spec.file)
            if (!f.exists()) throw IllegalStateException("缺少头文件 ${spec.file}")
            val buf = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
            val dims = intArrayOf(1536, 1536, 1536, 1536, 1536, 1536, 1280)
            val total = dims.sum()
            val need = (total * 3 + 1) * 4
            if (buf.remaining() < need) throw IllegalStateException("头文件尺寸不足：${buf.remaining()}/$need")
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
            // PE-G：未压缩原图，短边缩放到 448 后中心裁
            val pegView = resizeShortThenCrop(img, S_PEG)
            // PE-L：长边压到 1024（LANCZOS），5 个视图都基于它
            val pelSrc = capLongSide(img, CAP_PEL)
            val pelViews = arrayOf(
                resizeShortThenCrop(pelSrc, S_PEL),
                nativeCentre(pelSrc, S_PEL),
                spreadCrop(pelSrc, S_PEL, 0.0f),
                spreadCrop(pelSrc, S_PEL, 0.25f),
                spreadCrop(pelSrc, S_PEL, 1.0f),
            )
            val (pelLogit, viewLogits) = scorePel(pelViews)
            val pegLogit = scorePeg(pegView)
            val zp = Fusion.rankNormalise(pelLogit.toDouble(), refPel!!)
            val zg = Fusion.rankNormalise(pegLogit.toDouble(), refPeg!!)
            val score = ((W_PEL * zp + W_PEG * zg) / (W_PEL + W_PEG)).toFloat()
            val (tUnc, tAi) = thresholds!!
            val verdict = when {
                score >= tAi -> "likely_ai"
                score >= tUnc -> "uncertain"
                else -> "likely_real"
            }
            // policy.display: 0.5 在不确定线，0.9 在 AI 线（仅展示用，非校准概率）
            val p = Fusion.displayP(score.toDouble(), tUnc, tAi).toFloat()
            val spread = if (viewLogits.isEmpty()) 0f else
                (viewLogits.maxOrNull() ?: 0f) - (viewLogits.minOrNull() ?: 0f)
            Result(
                score, p, verdict, pelLogit, pegLogit,
                System.currentTimeMillis() - t0, loadMs,
                viewSpread = spread, viewLogits = viewLogits,
            )
        } catch (t: Throwable) {
            Result(0f, 0f, "error", 0f, 0f, System.currentTimeMillis() - t0, 0, t.message ?: "Mesmer 推理失败")
        }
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

    /** 长边压到 maxSide（Pillow LANCZOS） */
    private fun capLongSide(src: Img, maxSide: Int): Img {
        if (maxSide <= 0 || max(src.w, src.h) <= maxSide) return src
        val k = maxSide.toDouble() / max(src.w, src.h)
        val nw: Int; val nh: Int
        if (src.w >= src.h) { nw = maxSide; nh = max(1, (src.h * k).roundToInt()) }
        else { nw = max(1, (src.w * k).roundToInt()); nh = maxSide }
        return Img(Resampler.resize(src.data, src.w, src.h, nw, nh, Resampler.Filter.LANCZOS), nw, nh)
    }

    /** 视图 A：短边 -> S（Pillow BICUBIC），中心 SxS 裁剪 */
    private fun resizeShortThenCrop(src: Img, S: Int): IntArray {
        val s = S.toDouble() / min(src.w, src.h)
        val nw = max(S, (src.w * s).roundToInt())
        val nh = max(S, (src.h * s).roundToInt())
        val scaled = Resampler.resize(src.data, src.w, src.h, nw, nh, Resampler.Filter.BICUBIC)
        return cropSquare(Img(scaled, nw, nh), S, (nw - S) / 2, (nh - S) / 2)
    }

    /** 视图 Bc：原生像素中心裁剪；短边不足 S 时先放大 */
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
        val s = S.toDouble() / min(src.w, src.h)
        val nw = max(S, (src.w * s).roundToInt())
        val nh = max(S, (src.h * s).roundToInt())
        return Img(Resampler.resize(src.data, src.w, src.h, nw, nh, Resampler.Filter.BICUBIC), nw, nh)
    }

    private fun cropSquare(src: Img, S: Int, x0: Int, y0: Int): IntArray {
        val out = IntArray(S * S)
        for (y in 0 until S) {
            System.arraycopy(src.data, (y0 + y) * src.w + x0, out, y * S, S)
        }
        return out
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

    /** PE-L：5 个 336 视图一次批量推理，返回平均 logit 与 5 个视图的 logit */
    private fun scorePel(views: Array<IntArray>): Pair<Float, FloatArray> {
        val session = loadSession(ID_PEL)
        val n = views.size
        val plane = 3 * S_PEL * S_PEL
        val data = FloatArray(n * plane)
        for ((i, v) in views.withIndex()) {
            System.arraycopy(toTensor(v, S_PEL), 0, data, i * plane, plane)
        }
        return OnnxTensor.createTensor(
            env, FloatBuffer.wrap(data), longArrayOf(n.toLong(), 3, S_PEL.toLong(), S_PEL.toLong())
        ).use { t ->
            session.run(mapOf(session.inputNames.first() to t)).use { res ->
                val raw = flattenN(res.get(0).value)
                if (raw.size != n) throw IllegalStateException("PE-L 输出数量异常：${raw.size}/${n}")
                raw.sum() / n to raw
            }
        }
    }

    /** PE-G：a -> x，b/c/d 串行，再算头 */
    private fun scorePeg(view: IntArray): Float {
        val a = loadSession(ID_A); val b = loadSession(ID_B)
        val c = loadSession(ID_C); val d = loadSession(ID_D)
        val data = toTensor(view, S_PEG)
        val tokens = OnnxTensor.createTensor(
            env, FloatBuffer.wrap(data), longArrayOf(1, 3, S_PEG.toLong(), S_PEG.toLong())
        ).use { p ->
            a.run(mapOf(nameOf(a, "pixels") to p)).use { ra ->
                flattenN(ra.get(0).value).also {
                    if (it.size != 1024 * 1536) throw IllegalStateException("PE-G x 尺寸异常：${it.size}")
                }
            }
        }
        return OnnxTensor.createTensor(env, FloatBuffer.wrap(tokens), longArrayOf(1, 1024, 1536)).use { xt ->
            // b/c/d 都只依赖 x，可三路并行；b/c 的第 1 输出才是统计 s25/s38
            val xName = nameOf(b, "x")
            if (bcdParallel) {
                runBlocking {
                    val f25 = async(kotlinx.coroutines.Dispatchers.Default) {
                        b.run(mapOf(xName to xt)).use { rb -> flattenN(rb.get(1).value) }
                    }
                    val f38 = async(kotlinx.coroutines.Dispatchers.Default) {
                        c.run(mapOf(nameOf(c, "x") to xt)).use { rc -> flattenN(rc.get(1).value) }
                    }
                    val fd = async(kotlinx.coroutines.Dispatchers.Default) {
                        d.run(mapOf(nameOf(d, "x") to xt)).use { rd ->
                            Pair(flattenN(rd.get(0).value), flattenN(rd.get(1).value))
                        }
                    }
                    val s25 = f25.await(); val s38 = f38.await(); val tail = fd.await()
                    pegLogit(s25, s38, tail.first, tail.second)
                }
            } else {
                val s25 = b.run(mapOf(xName to xt)).use { rb -> flattenN(rb.get(1).value) }
                val s38 = c.run(mapOf(nameOf(c, "x") to xt)).use { rc -> flattenN(rc.get(1).value) }
                val tail = d.run(mapOf(nameOf(d, "x") to xt)).use { rd ->
                    Pair(flattenN(rd.get(0).value), flattenN(rd.get(1).value))
                }
                pegLogit(s25, s38, tail.first, tail.second)
            }
        }
    }

    /** ONNX 输入名不写死：优先常见名，最后取第一个 */
    private fun nameOf(session: OrtSession, preferred: String): String {
        val names = session.inputNames
        if (preferred in names) return preferred
        for (c in listOf("x", "pixels", "input", "image")) if (c in names) return c
        return names.first()
    }

    /** 头：fp16 round + 按 dims 分块 L2 归一 + 标准化 + 线性 */
    private fun pegLogit(s25: FloatArray, s38: FloatArray, s50: FloatArray, pooled: FloatArray): Float {
        val dims = intArrayOf(1536, 1536, 1536, 1536, 1536, 1536, 1280)
        val joined = FloatArray(s25.size + s38.size + s50.size + pooled.size)
        if (joined.size != dims.sum()) {
            throw IllegalStateException("PE-G 特征维度异常：${joined.size}/${dims.sum()}")
        }
        System.arraycopy(s25, 0, joined, 0, s25.size)
        System.arraycopy(s38, 0, joined, s25.size, s38.size)
        System.arraycopy(s50, 0, joined, s25.size + s38.size, s50.size)
        System.arraycopy(pooled, 0, joined, s25.size + s38.size + s50.size, pooled.size)
        val h = head!!
        if (joined.size != h.w.size) {
            throw IllegalStateException("PE-G 头维度不符：特征 ${joined.size} vs 权重 ${h.w.size}")
        }
        val x = FloatArray(joined.size)
        var off = 0
        for (d in dims) {
            var norm = 0.0
            for (i in 0 until d) {
                // 先 clamp 再舍入，与官方 clamp(-65000, 65000).half() 一致
                val v = Fp16.round(joined[off + i])   // Fp16.round 内部已按官方 clamp ±65000
                x[off + i] = v
                norm += v.toDouble() * v
            }
            val inv = 1.0 / kotlin.math.sqrt(norm).coerceAtLeast(1e-12)
            for (i in 0 until d) x[off + i] = (x[off + i] * inv).toFloat()
            off += d
        }
        var dot = h.b.toDouble()
        for (i in x.indices) dot += ((x[i] - h.mu[i]) / h.sd[i]) * h.w[i]
        return dot.toFloat()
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

    // ---------------------------------------------------------------- 局部热点

    data class HeatmapResult(
        val boxes: List<HotspotBox>,       // 只含达到单窗口 AI 线的窗口
        val tiles: List<TileScore>,        // 全部窗口（原图坐标）
        val evidence: List<EvidenceItem>,
        val cropCount: Int,
        val hotCount: Int,
        val uncertainCount: Int,
        val summary: Classifier.Tiles?,
    )

    /**
     * 局部热点：与官方 heatmap 相同的网格（min 16 / max 32 个窗口，均匀铺满），
     * 每个窗口按 PE-L 的 native 336 裁剪单独打分，只把越过单窗口 AI 线的窗口作为红框。
     * 旧实现把全部窗口都当热点画出来，真实照片上会满屏红框。
     */
    @Synchronized
    fun heatmap(src: Bitmap, maxCrops: Int = HEAT_MAX_CROPS): HeatmapResult {
        ensureSessions()
        ensureMeta()
        val img = rgbPixels(src)
        val capped = capLongSide(img, CAP_PEL)
        val base = upscaleShort(capped, S_PEL)
        val S = S_PEL
        val W = base.w; val H = base.h

        val (xs, ys) = mesmerGrid(W, H, S, 16, maxCrops.coerceIn(16, 64), 24)
        val crops = ys.flatMap { y -> xs.map { x -> Triple(x, y, cropSquare(base, S, x, y)) } }

        val scores = FloatArray(crops.size)
        var done = 0
        val session = loadSession(ID_PEL)
        val inName = session.inputNames.first()
        crops.chunked(16).forEach { chunk ->
            val n = chunk.size
            val plane = 3 * S * S
            val data = FloatArray(n * plane)
            chunk.forEachIndexed { i, crop ->
                System.arraycopy(toTensor(crop.third, S), 0, data, i * plane, plane)
            }
            OnnxTensor.createTensor(
                env, FloatBuffer.wrap(data), longArrayOf(n.toLong(), 3, S.toLong(), S.toLong())
            ).use { t ->
                session.run(mapOf(inName to t)).use { res ->
                    val raw = flattenN(res.get(0).value)
                    if (raw.size != n) throw IllegalStateException("热点输出数量异常：${raw.size}/${n}")
                    System.arraycopy(raw, 0, scores, done, n)
                    done += n
                }
            }
        }

        // 坐标以 base 为基准映射回原图（旧实现用 capped，短边放大时框会偏）
        val (tUnc, tAi) = cropTh!!
        val sx = base.w.toFloat() / img.w
        val sy = base.h.toFloat() / img.h
        val tiles = ArrayList<TileScore>(crops.size)
        val boxes = ArrayList<HotspotBox>()
        var hot = 0; var unc = 0
        crops.forEachIndexed { i, (x, y, _) ->
            val sc = scores[i]
            val rect = android.graphics.Rect(
                (x / sx).roundToInt().coerceIn(0, img.w),
                (y / sy).roundToInt().coerceIn(0, img.h),
                ((x + S) / sx).roundToInt().coerceIn(0, img.w),
                ((y + S) / sy).roundToInt().coerceIn(0, img.h),
            )
            tiles += TileScore(rect, sc)
            if (sc >= tAi) { hot++; boxes += HotspotBox(rect, sc, "mesmer") }
            else if (sc >= tUnc) unc++
        }
        boxes.sortByDescending { it.score }

        val summary = Classifier.tilesFrom(scores.toList())
        val evidence = mutableListOf<EvidenceItem>()
        val frac = if (crops.isEmpty()) 0f else hot.toFloat() / crops.size
        evidence += EvidenceItem(
            "局部热点",
            "${crops.size} 个 336px 窗口中 $hot 处越过单窗口 AI 线（frac_likely_ai ${"%.2f".format(frac)}）、" +
                    "$unc 处处于不确定带" +
                    if (hot > 0) "；红框为疑似生成区域，不影响整图分数与结论" else "",
            hot > 0
        )
        if (hot == 0) {
            evidence += EvidenceItem(
                "无局部热点",
                "所有窗口都低于单窗口 AI 线（可能整图一致真实，或生成区域恰好落在窗口之外）",
                false
            )
        }
        return HeatmapResult(boxes, tiles, evidence, crops.size, hot, unc, summary)
    }

    /**
     * 释放全部会话。必须与 [predict] / [heatmap] 互斥：
     * 异步热点仍在 session.run 时 close 会释放 native handle，触发难以复现的原生崩溃。
     */
    @Synchronized
    fun releaseAll() {
        sessions.values.forEach { runCatching { it.close() } }
        sessions.clear()
        head = null
    }

    /** Mesmer 会话常驻占用（文件大小近似），供 OrtEngine 的内存预算扣除 */
    fun residentBytes(): Long = COMPONENTS.sumOf { id ->
        reg.get(id)?.bytes ?: 0L
    }
}

/**
 * 官方 grid：均匀铺满的 nx × ny（不是"步长累加 + 补边"），
 * 先按 overlap 估算，再在 [minCrops, maxCrops] 内增减。
 */
internal fun mesmerGrid(W: Int, H: Int, S: Int, minCrops: Int, maxCrops: Int, minStride: Int): Pair<List<Int>, List<Int>> {
    val step = S * 0.5
    var nx = if (W <= S) 1 else ceil((W - S) / step).toInt() + 1
    var ny = if (H <= S) 1 else ceil((H - S) / step).toInt() + 1
    nx = nx.coerceAtLeast(1); ny = ny.coerceAtLeast(1)
    val mx = max(nx, max(0, W - S) / minStride + 1)
    val my = max(ny, max(0, H - S) / minStride + 1)
    var guard = 0
    while (nx * ny < minCrops && (nx < mx || ny < my) && guard++ < 256) {
        if (((W - S).toDouble() / nx >= (H - S).toDouble() / ny && nx < mx) || ny >= my) nx++ else ny++
    }
    while (nx * ny > maxCrops && guard++ < 256) {
        if (nx >= ny) { if (nx > 1) nx-- else ny-- } else { if (ny > 1) ny-- else nx-- }
    }
    val xs = if (nx > 1) (0 until nx).map { (it * (W - S).toDouble() / (nx - 1)).roundToInt() }
    else listOf(max(0, (W - S) / 2))
    val ys = if (ny > 1) (0 until ny).map { (it * (H - S).toDouble() / (ny - 1)).roundToInt() }
    else listOf(max(0, (H - S) / 2))
    return xs to ys
}
