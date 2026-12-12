package com.aidetector.offline.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.exp

data class ModelOutput(
    val modelId: String,
    val aiProb: Float,
    val probs: FloatArray,
    val ms: Long,
    val error: String? = null,
) {
    val ok get() = error == null
}

/**
 * ONNX Runtime 封装：按需加载、串行推理、失败可重试。
 * 会话常驻以减少重复加载，但总占用超过约 3.2GB 时按最近最少使用淘汰，
 * 避免「对比」模式一次勾选全部模型把内存打满。
 */
class OrtEngine(private val ctx: Context) {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val sessions = HashMap<String, OrtSession>()
    private val failed = HashSet<String>()
    private val lastError = HashMap<String, String>()
    private val sizes = HashMap<String, Long>()
    private val lastUsed = HashMap<String, Long>()
    private var totalBytes = 0L
    /** TruFor 的 loc [1,1,512,512] 定位图，随 det 一并提取，零额外推理 */
    private var truforLoc: FloatArray? = null

    fun consumeTruforLoc(): FloatArray? {
        val v = truforLoc
        truforLoc = null
        return v
    }

    private companion object {
        const val MEMORY_BUDGET = 3_200_000_000L   // 约 3.2GB，低于 6GB 设计上限
    }

    @Synchronized
    fun load(spec: ModelSpec): OrtSession? {
        sessions[spec.id]?.let {
            lastUsed[spec.id] = System.currentTimeMillis()
            return it
        }
        if (spec.id in failed) return null
        return try {
            val f = ModelRegistry.modelsDir(ctx).let { File(it, spec.file) }
            require(f.exists()) { "模型文件缺失: ${spec.file}" }
            evictIfNeeded(spec.bytes)
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(4)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            val s = env.createSession(f.absolutePath, opts)
            sessions[spec.id] = s
            sizes[spec.id] = spec.bytes.coerceAtLeast(0)
            totalBytes += spec.bytes.coerceAtLeast(0)
            lastUsed[spec.id] = System.currentTimeMillis()
            lastError.remove(spec.id)
            s
        } catch (t: Throwable) {
            failed += spec.id
            lastError[spec.id] = t.message ?: "模型加载失败"
            null
        }
    }

    /** 释放最久未用的会话，直到能容纳新模型 */
    private fun evictIfNeeded(incoming: Long) {
        if (incoming <= 0) return
        while (totalBytes + incoming > MEMORY_BUDGET && sessions.isNotEmpty()) {
            val victim = lastUsed.entries
                .filter { it.key in sessions }
                .minByOrNull { it.value }?.key ?: break
            sessions.remove(victim)?.let { runCatching { it.close() } }
            totalBytes -= sizes.remove(victim) ?: 0L
            lastUsed.remove(victim)
        }
    }

    @Synchronized
    fun run(spec: ModelSpec, src: android.graphics.Bitmap, capLongest: Int = 0): ModelOutput {
        val t0 = System.currentTimeMillis()
        val session = load(spec)
            ?: return ModelOutput(
                spec.id, 0f, FloatArray(0), 0,
                lastError[spec.id] ?: "模型加载失败"
            )
        return try {
            val tensorData = ImagePipeline.toTensor(src, spec, capLongest)
            val (w, h) = ImagePipeline.dimsOf(src, spec, capLongest)
            val shape = longArrayOf(1, 3, h.toLong(), w.toLong())
            OnnxTensor.createTensor(env, FloatBuffer.wrap(tensorData), shape).use { input ->
                session.run(mapOf(spec.inputName to input)).use { res ->
                    // TruFor 的第二个输出 loc 是像素级定位图，顺带提取
                    if (spec.id == "trufor" && res.size() > 1) {
                        truforLoc = flattenDeep(res.get(1).value)
                    }
                    val raw = flatten(res.get(0).value)
                    val probs = when {
                        raw.isEmpty() -> FloatArray(0)
                        spec.output == "prob" -> {
                            if (raw.size == 1) {
                                val p = raw[0].coerceIn(0f, 1f)
                                floatArrayOf(p, 1f - p)
                            } else raw.map { it.coerceIn(0f, 1f) }.toFloatArray()
                        }
                        spec.output == "sigmoid" || raw.size == 1 -> floatArrayOf(
                            sigmoid(raw[0]), 1f - sigmoid(raw[0])
                        )
                        else -> softmax(raw)
                    }
                    if (probs.isEmpty()) {
                        ModelOutput(
                            spec.id, 0f, FloatArray(0),
                            System.currentTimeMillis() - t0,
                            "模型输出为空，可能是不支持的输出形状"
                        )
                    } else {
                        val ai = if (spec.aiIndex.isEmpty()) probs.getOrElse(0) { 0f }
                        else spec.aiIndex.sumOf { probs.getOrElse(it) { 0f }.toDouble() }.toFloat()
                        lastUsed[spec.id] = System.currentTimeMillis()
                        ModelOutput(
                            spec.id, ai.coerceIn(0f, 1f), probs,
                            System.currentTimeMillis() - t0
                        )
                    }
                }
            }
        } catch (t: Throwable) {
            // 推理失败不永久拉黑：可能是瞬时内存不足，下次可重试
            sessions.remove(spec.id)?.let { runCatching { it.close() } }
            totalBytes -= sizes.remove(spec.id) ?: 0L
            lastUsed.remove(spec.id)
            lastError[spec.id] = t.message ?: "推理失败"
            ModelOutput(
                spec.id, 0f, FloatArray(0),
                System.currentTimeMillis() - t0,
                t.message ?: "推理失败"
            )
        }
    }

    /** 文件被替换/删除后调用：关闭会话并清除失败标记，下次重新加载 */
    @Synchronized
    fun release(id: String) {
        sessions.remove(id)?.let { runCatching { it.close() } }
        totalBytes -= sizes.remove(id) ?: 0L
        lastUsed.remove(id)
        failed.remove(id)
        lastError.remove(id)
    }

    @Synchronized
    fun releaseAll() {
        sessions.values.forEach { runCatching { it.close() } }
        sessions.clear()
        sizes.clear()
        lastUsed.clear()
        failed.clear()
        lastError.clear()
        totalBytes = 0L
    }

    @Synchronized
    fun isLoaded(id: String) = sessions.containsKey(id)

    /** 深度展平任意嵌套数组（loc 是 [1,1,512,512]） */
    private fun flattenDeep(v: Any?): FloatArray {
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

    private fun flatten(v: Any?): FloatArray = when (v) {
        is Array<*> -> {
            val first = v.firstOrNull()
            when (first) {
                is FloatArray -> first
                is Array<*> -> (first.firstOrNull() as? FloatArray) ?: FloatArray(0)
                else -> FloatArray(0)
            }
        }
        is FloatArray -> v
        else -> FloatArray(0)
    }

    private fun softmax(x: FloatArray): FloatArray {
        if (x.isEmpty()) return x
        val m = x.max()
        val e = FloatArray(x.size) { exp((x[it] - m).toDouble()).toFloat() }
        val s = e.sum()
        return FloatArray(x.size) { e[it] / s }
    }

    private fun sigmoid(x: Float) = (1.0 / (1.0 + exp(-x.toDouble()))).toFloat()
}
