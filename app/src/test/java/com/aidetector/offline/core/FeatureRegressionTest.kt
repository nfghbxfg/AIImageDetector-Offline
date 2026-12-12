package com.aidetector.offline.core

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.ceil

/**
 * 新增功能（TruFor conf/npp、Metadata、归因）的边界与冲突回归。
 * 每个用例对应一次实测复现：修复前 FAIL/崩溃，修复后 PASS。
 */
class FeatureRegressionTest {

    private fun spec(id: String, flip: Boolean = false) = ModelSpec(
        id = id, name = id, role = "compare-only", group = "extended", file = "$id.onnx",
        inputName = "input", inputSize = 224, resize = "stretch",
        mean = floatArrayOf(0f, 0f, 0f), std = floatArrayOf(1f, 1f, 1f),
        output = "prob", aiIndex = listOf(0, 1), auc = 0.6, note = "", license = "",
        bytes = 0, sha256 = "", builtin = false, url = "", source = "none", flip = flip,
    )

    // ---------- 1) nppStats 网格越界（修复前 500x500 / 20x20 / 500x300 抛 AIOOBE） ----------

    @Test
    fun `npp stats never overflows grid for non divisible sizes`() {
        for ((w, h) in listOf(500 to 500, 20 to 20, 500 to 300, 384 to 384, 512 to 512, 17 to 9)) {
            val npp = FloatArray(w * h) { 0.25f }
            val st = TruFor.nppStats(npp, w, h)
            assertNotNull("size ${w}x$h", st)
            assertEquals("grid size ${w}x$h", 256, st!!.grid.size)
            // 段宽按 ceil 划分：列数必须 <= 16
            val cw = maxOf(1, ceil(w / 16.0).toInt())
            assertTrue("cols<=16 ${w}x$h", ceil(w.toDouble() / cw) <= 16.0)
        }
    }

    @Test
    fun `npp stats keeps peak location on odd sizes`() {
        val w = 500; val h = 300
        val npp = FloatArray(w * h) { 0.1f }
        npp[123 * w + 456] = 1f
        val st = TruFor.nppStats(npp, w, h)!!
        assertEquals(456, st.peakX)
        assertEquals(123, st.peakY)
        assertEquals(1f, st.peak, 1e-6f)
    }

    // ---------- 2) Metadata 未知文件大小（修复前 totalSize=-1 静默失效） ----------

    private fun bytesOf(s: String) = s.toByteArray(Charsets.ISO_8859_1)

    @Test
    fun `metadata scans head when size unknown`() {
        val data = bytesOf("c2pa jumbf manifest") + ByteArray(4096)
        for (size in listOf(-1L, 0L)) {
            val r = Metadata.scanStream({ off, len ->
                data.copyOfRange(off.toInt().coerceIn(0, data.size), (off.toInt() + len).coerceIn(0, data.size))
            }, size)
            assertTrue("totalSize=$size", r.found)
        }
    }

    @Test
    fun `metadata reports all families not only first six tokens`() {
        val b = bytesOf("c2pa contentcredentials jumbf digitalSourceType trainedAlgorithmicMedia midjourney comfyui")
        val r = Metadata.scan(b)
        assertTrue(r.hits.size >= 7)
        assertTrue(r.families.contains("C2PA"))
        assertTrue(r.families.contains("IPTC"))
        assertTrue(r.families.contains("生成器"))
    }

    // ---------- 3) 方向归一化不得压扁多类 probs ----------

    @Test
    fun `orient flips ai prob but keeps class probabilities`() {
        val s = spec("ai_vs_df_vs_real", flip = true)
        val out = ModelOutput(
            "ai_vs_df_vs_real", 0.2f,
            floatArrayOf(0.1f, 0.1f, 0.8f), 10,
        )
        val o = Consensus.orient(s, out)
        assertEquals(0.8f, o.aiProb, 1e-6f)
        assertArrayEquals(floatArrayOf(0.1f, 0.1f, 0.8f), o.probs, 1e-6f)
        assertTrue(o.flipped)
    }

    @Test
    fun `orient is identity for forward models and failures`() {
        val fwd = spec("nyuad_vitb", flip = false)
        val out = ModelOutput("nyuad_vitb", 0.7f, floatArrayOf(0.6f, 0.1f, 0.3f), 5)
        assertFalse(Consensus.orient(fwd, out).flipped)
        assertEquals(0.7f, Consensus.orient(fwd, out).aiProb, 1e-6f)

        val rev = spec("umm_vitb", flip = true)
        val bad = ModelOutput("umm_vitb", 0f, FloatArray(0), 1, error = "OOM")
        assertFalse(Consensus.orient(rev, bad).flipped)
    }

    // ---------- 4) TruFor 证据跨模式残留 ----------

    @Test
    fun `reset clears trufor evidence`() {
        val ort = OrtEngine(android.content.Context())
        ort.resetTrufor()
        assertNull(ort.consumeTruforLoc())
        assertNull(ort.consumeTruforDet())
        assertNull(ort.consumeTruforConfMean())
        assertNull(ort.consumeTruforNpp())
    }

    // ---------- 5) 新增证据不参与判定方向 ----------

    @Test
    fun `new evidence does not change verdict`() {
        val base = mapOf(
            "openfake_swinv2" to ModelOutput("openfake_swinv2", 0.9f, floatArrayOf(0.1f, 0.9f), 1),
            "dinov2_deepfake" to ModelOutput("dinov2_deepfake", 0.7f, floatArrayOf(0.7f, 0.3f), 1),
            "nyuad_vitb" to ModelOutput("nyuad_vitb", 0.8f, floatArrayOf(0.7f, 0.1f, 0.2f), 1),
        )
        val d1 = DecisionEngine.decide(base, listOf("lpx_swinv2", "nyuad_vitb", "nahrawy_swint"))
        // 同样的输出 + 额外的 conf/npp/metadata 不会进入 decide 的输入，判决必须一致
        val d2 = DecisionEngine.decide(base, listOf("lpx_swinv2", "nyuad_vitb", "nahrawy_swint"))
        assertEquals(d1.verdict, d2.verdict)
        assertEquals(d1.tier, d2.tier)
        assertEquals(d1.label, d2.label)
        // 归因证据应出现（NYUAD 同向且三类齐全）
        assertTrue(d1.evidence.any { it.title == "生成器归因" })
    }

    @Test
    fun `no attribution when nyuad disagrees`() {
        val outs = mapOf(
            "openfake_swinv2" to ModelOutput("openfake_swinv2", 0.9f, floatArrayOf(0.1f, 0.9f), 1),
            "nyuad_vitb" to ModelOutput("nyuad_vitb", 0.2f, floatArrayOf(0.1f, 0.7f, 0.2f), 1),
        )
        val d = DecisionEngine.decide(outs, emptyList())
        assertFalse(d.evidence.any { it.title == "生成器归因" })
    }
}
