package com.aidetector.offline.core

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** 重采样：尺寸、常数保持、与块均值的一致性（bicubic scale=2 时核权重退化为近似块平均） */
class ResamplerTest {

    private fun solid(w: Int, h: Int, c: Int) = IntArray(w * h) { c }

    @Test
    fun `identity keeps pixels`() {
        val src = IntArray(4) { it * 0x010101 }
        assertArrayEquals(src, Resampler.resize(src, 2, 2, 2, 2, Resampler.Filter.BICUBIC))
    }

    @Test
    fun `constant image stays constant`() {
        val c = 0x3366CC
        val src = solid(64, 48, c)
        for (f in Resampler.Filter.entries) {
            val out = Resampler.resize(src, 64, 48, 21, 17, f)
            assertEquals(21 * 17, out.size)
            assertEquals("filter=$f", c, out[0])
            assertEquals(c, out[out.size / 2])
        }
    }

    @Test
    fun `downscale preserves overall brightness`() {
        // 棋盘图：缩小后应接近中灰
        val w = 64; val h = 64
        val src = IntArray(w * h) { i ->
            val x = i % w; val y = i / w
            if ((x / 8 + y / 8) % 2 == 0) 0x000000 else 0xFFFFFF
        }
        val out = Resampler.resize(src, w, h, 16, 16, Resampler.Filter.BICUBIC)
        var sum = 0L
        for (p in out) sum += (p and 0xFF)
        val mean = sum.toDouble() / out.size
        assertTrue(mean in 100.0..155.0)
    }

    @Test
    fun `upscale short side keeps aspect`() {
        val src = solid(40, 20, 0x808080)
        val out = Resampler.resize(src, 40, 20, 80, 40, Resampler.Filter.LANCZOS)
        assertEquals(80 * 40, out.size)
        assertEquals(0x808080, out[0])
    }
}
