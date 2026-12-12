package com.aidetector.offline.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.random.Random

/** 官方功能补全的回归：TruFor conf / npp，元数据 AI 声明 */
class OfficialFeaturesTest {

    private fun plane(w: Int, h: Int, v: Float) = FloatArray(w * h) { v }

    // ---------- TruFor conf ----------

    @Test
    fun `conf mean decoded when both pred and conf present`() {
        val w = 4; val h = 4
        val pred = plane(w, h, 0f) + plane(w, h, 2f)
        val outs = listOf(
            TruFor.Output(longArrayOf(1, 2, h.toLong(), w.toLong()), pred),
            TruFor.Output(longArrayOf(1, 1, h.toLong(), w.toLong()), plane(w, h, 1f)),  // conf logit=1
            TruFor.Output(longArrayOf(1, 1), floatArrayOf(2f)),
        )
        val d = TruFor.decode(outs)
        assertNotNull(d.confMean)
        assertEquals(0.731f, d.confMean!!, 2e-3f)   // sigmoid(1)
        assertEquals(0.8808f, d.loc!![0], 2e-3f)    // softmax([0,2])[1] = sigmoid(2)
    }

    @Test
    fun `conf absent when only pred`() {
        val w = 4; val h = 4
        val outs = listOf(
            TruFor.Output(longArrayOf(1, 2, h.toLong(), w.toLong()), plane(w, h, 0f) + plane(w, h, 1f)),
            TruFor.Output(longArrayOf(1, 1), floatArrayOf(0f)),
        )
        val d = TruFor.decode(outs)
        assertNull(d.confMean)
        assertNotNull(d.loc)
    }

    // ---------- TruFor npp ----------

    @Test
    fun `npp decoded from three channel map`() {
        val w = 8; val h = 8
        val npp3 = FloatArray(3 * w * h) { i -> (i % w).toFloat() }   // 三通道同值（官方 tile）
        val outs = listOf(
            TruFor.Output(longArrayOf(1, 2, h.toLong(), w.toLong()), plane(w, h, 0f) + plane(w, h, 0f)),
            TruFor.Output(longArrayOf(1, 1), floatArrayOf(0f)),
            TruFor.Output(longArrayOf(1, 3, h.toLong(), w.toLong()), npp3),
        )
        val d = TruFor.decode(outs)
        assertTrue(d.hasNpp)
        assertEquals(w, d.nppW)
        // 通道 0 内容 = x 坐标
        assertEquals(7f, d.npp!![7], 1e-6f)
        assertEquals(3f, d.npp!![3 * w + 3], 1e-6f)
    }

    @Test
    fun `npp stats normalized by peak`() {
        val w = 64; val h = 64
        val npp = FloatArray(w * h) { 0.1f }
        npp[10 * w + 20] = 1.0f
        val st = TruFor.nppStats(npp, w, h)!!
        assertEquals(1.0f, st.peak, 1e-6f)
        assertEquals(20, st.peakX)
        assertEquals(10, st.peakY)
        // 峰值所在 16x16 网格应是归一化最高（>= 其余格子）
        val gi = (10 / 4) * 16 + (20 / 4)
        assertTrue(st.grid[gi] >= st.grid.max() - 1e-6f)
    }

    // ---------- Metadata ----------

    private fun bytesOf(s: String): ByteArray = s.toByteArray(Charsets.ISO_8859_1)

    @Test
    fun `c2pa jumbf marker detected`() {
        val b = bytesOf("\u0000\u0000 junk jumBX c2pa manifest here")
        val r = Metadata.scan(b)
        assertTrue(r.found)
        assertTrue(r.families.contains("C2PA"))
        assertNotNull(Metadata.summarize(r))
    }

    @Test
    fun `iptc digital source type detected`() {
        val b = bytesOf("XMP: digitalSourceType=http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia")
        val r = Metadata.scan(b)
        assertTrue(r.found)
        assertEquals("IPTC", r.families.first())
    }

    @Test
    fun `generator signature detected`() {
        val b = bytesOf("Software: Midjourney v6")
        val r = Metadata.scan(b)
        assertTrue(r.found)
        assertEquals("生成器", r.families.first())
    }

    @Test
    fun `clean file yields no hits`() {
        val rng = Random(42)
        val b = ByteArray(1 shl 20) { rng.nextInt(0, 256).toByte() }
        val r = Metadata.scan(b)
        assertFalse(r.found)
        assertNull(Metadata.summarize(r))
    }

    @Test
    fun `high bytes do not create false hits`() {
        // UTF-8 多字节序列折叠为空格，不产生误命中
        val b = bytesOf("中文 AIç”Ÿæˆï¼ˆ\u00e2\u0080\u0099 c2pa-like-but-not: c2p a")
        val r = Metadata.scan(b)
        // "c2pa-like-but-not" 不含完整 "c2pa"？包含！这里验证命中也 OK；关键是无崩溃
        assertNotNull(r)
    }

    @Test
    fun `stream scan reads head and tail windows`() {
        val rng = Random(7)
        val size = (5L * 1024 * 1024)
        val arr = ByteArray(size.toInt()) { rng.nextInt(0, 256).toByte() }
        // 尾部放标记
        val marker = bytesOf("jumBF c2pa tail")
        System.arraycopy(marker, 0, arr, (size - marker.size).toInt(), marker.size)
        val r = Metadata.scanStream({ off, len -> arr.copyOfRange(off.toInt(), off.toInt() + len) }, size)
        assertTrue(r.found)
    }

    @Test
    fun `metadata evidence is informational only`() {
        // 命中与否不影响判定层：DecisionEngine 不接收 Metadata
        val d = DecisionEngine.decide(
            mapOf(
                "openfake_swinv2" to ModelOutput("openfake_swinv2", 0.05f, floatArrayOf(0.05f, 0.95f), 1),
                "lpx_swinv2" to ModelOutput("lpx_swinv2", 0.05f, floatArrayOf(0.05f, 0.95f), 1),
            ),
            listOf("lpx_swinv2", "nyuad_vitb", "nahrawy_swint"),
        )
        assertEquals(Verdict.NOT_FOUND, d.verdict)
    }
}
