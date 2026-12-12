package com.aidetector.offline.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.exp

/** TruFor 输出解码的回归测试：官方 forward 顺序是 pred, conf, det, npp */
class TruForTest {

    private fun sig(x: Float) = (1.0 / (1.0 + exp(-x.toDouble()))).toFloat()

    private fun plane(w: Int, h: Int, v: Float) = FloatArray(w * h) { v }

    @Test
    fun `official order decodes det from scalar and loc from two channel map`() {
        val w = 8; val h = 8
        val ch0 = plane(w, h, 0f)
        val ch1 = plane(w, h, 2f)
        val pred = ch0 + ch1
        val outs = listOf(
            TruFor.Output(longArrayOf(1, 2, h.toLong(), w.toLong()), pred),
            TruFor.Output(longArrayOf(1, 1, h.toLong(), w.toLong()), plane(w, h, 0f)),
            TruFor.Output(longArrayOf(1, 1), floatArrayOf(2f)),
            TruFor.Output(longArrayOf(1, 3, h.toLong(), w.toLong()), FloatArray(3 * w * h)),
        )
        val d = TruFor.decode(outs)
        assertEquals(sig(2f), d.det, 1e-4f)
        assertNotNull(d.loc)
        assertEquals(w, d.locW)
        assertEquals(h, d.locH)
        // softmax([0,2])[1]
        assertEquals(sig(2f), d.loc!![0], 1e-4f)
    }

    @Test
    fun `shuffled outputs still decoded by shape`() {
        val w = 4; val h = 4
        val pred = plane(w, h, 0f) + plane(w, h, 1f)
        val outs = listOf(
            TruFor.Output(longArrayOf(1, 3, h.toLong(), w.toLong()), FloatArray(3 * w * h)),
            TruFor.Output(longArrayOf(1), floatArrayOf(-1f)),
            TruFor.Output(longArrayOf(1, 2, h.toLong(), w.toLong()), pred),
        )
        val d = TruFor.decode(outs)
        assertEquals(sig(-1f), d.det, 1e-4f)
        assertNotNull(d.loc)
        assertEquals(0.731f, d.loc!![0], 2e-3f)
    }

    @Test
    fun `missing det falls back to high quantile of anomaly map`() {
        val w = 4; val h = 4
        val map = FloatArray(w * h) { 0.01f }
        map[15] = 0.9f
        val d = TruFor.decode(listOf(TruFor.Output(longArrayOf(1, 1, h.toLong(), w.toLong()), map)))
        assertTrue(d.det > 0.5f)
        assertTrue(d.note.isNotEmpty())
    }

    @Test
    fun `boxes require absolute floor not just relative peak`() {
        val w = 64; val h = 64
        val quiet = FloatArray(w * h) { 0.02f }
        assertTrue(TruFor.boxes(quiet, w, h, 640, 480).isEmpty())

        val loud = FloatArray(w * h) { 0.02f }
        for (y in 8 until 24) for (x in 8 until 24) loud[y * w + x] = 0.92f
        val boxes = TruFor.boxes(loud, w, h, 640, 480)
        assertTrue(boxes.isNotEmpty())
        // 第一个框应落在左上 1/4 区域
        assertTrue(boxes.first().left < 320 && boxes.first().top < 240)
    }

    @Test
    fun `non square image keeps mapping proportional`() {
        val w = 128; val h = 64
        val loc = FloatArray(w * h) { 0f }
        for (y in 0 until h) for (x in 0 until w) if (x >= 96) loc[y * w + x] = 0.9f
        val boxes = TruFor.boxes(loc, w, h, 1000, 500)
        assertTrue(boxes.isNotEmpty())
        assertTrue(boxes.all { it.left >= 700 })
        assertNull(boxes.firstOrNull()?.let { if (it.right > 1000) it else null })
    }
}
