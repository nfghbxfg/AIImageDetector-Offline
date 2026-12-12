package com.aidetector.offline.core

import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * 热力图网格必须与官方 Mesmer heatmap 的 grid() 一致，
 * 否则"热点框"的位置会和模型真正看过的窗口错位。
 * 期望值由官方 Python 实现（overlap 0.5 / min 16 / max 32 / min_stride 24）生成。
 */
class HeatmapGridTest {

    private fun gridOf(w: Int, h: Int): Triple<Int, Int, Pair<List<Int>, List<Int>>> {
        val (xs, ys) = MesmerEngine.gridForTest(w, h, 336, 16, 32, 24)
        return Triple(xs.size, ys.size, xs to ys)
    }

    @Test
    fun `square image gets single window`() {
        val (nx, ny, p) = gridOf(336, 336)
        assertEquals(listOf(1, 1), listOf(nx, ny))
        assertEquals(listOf(0), p.first)
        assertEquals(listOf(0), p.second)
    }

    @Test
    fun `landscape 1024x768 matches official grid`() {
        val (nx, ny, p) = gridOf(1024, 768)
        assertEquals(listOf(6, 4), listOf(nx, ny))
        assertEquals(listOf(0, 138, 275, 413, 550, 688), p.first)
        assertEquals(listOf(0, 144, 288, 432), p.second)
    }

    @Test
    fun `square 1024 matches official grid`() {
        val (nx, ny, p) = gridOf(1024, 1024)
        assertEquals(listOf(5, 6), listOf(nx, ny))
        assertEquals(listOf(0, 172, 344, 516, 688), p.first)
        assertEquals(listOf(0, 138, 275, 413, 550, 688), p.second)
    }

    @Test
    fun `portrait 1008x672 matches official grid`() {
        val (nx, ny, p) = gridOf(1008, 672)
        assertEquals(listOf(6, 3), listOf(nx, ny))
        assertEquals(listOf(0, 134, 269, 403, 538, 672), p.first)
        assertEquals(listOf(0, 168, 336), p.second)
    }

    @Test
    fun `thin panorama keeps one row`() {
        val (nx, ny, p) = gridOf(672, 336)
        assertEquals(listOf(15, 1), listOf(nx, ny))
        assertEquals(0, p.second[0])
        assertEquals(336, p.first.last())
    }
}
