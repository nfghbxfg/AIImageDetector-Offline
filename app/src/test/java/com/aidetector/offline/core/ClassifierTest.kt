package com.aidetector.offline.core

import org.junit.Assert.assertEquals
import org.junit.Test

/** 六分类回归：重点覆盖"整图全 AI 不得被判成局部重绘"和"NPR 缺失仍能判完全生成" */
class ClassifierTest {

    private fun tiles(all: Float, n: Int = 20) = Classifier.tilesFrom(List(n) { all })

    @Test
    fun `uniform high tiles are pure gen not inpaint`() {
        val t = tiles(0.90f)
        val label = Classifier.classify(
            Verdict.AI, Classifier.Signals(primary = 0.92f, tiles = t)
        )
        assertEquals(SubLabel.PURE_GEN, label)
    }

    @Test
    fun `few hot tiles among low ones is inpaint`() {
        val scores = List(30) { if (it < 6) 0.92f else 0.12f }
        val t = Classifier.tilesFrom(scores)!!
        val label = Classifier.classify(
            Verdict.AI, Classifier.Signals(primary = 0.55f, tiles = t)
        )
        assertEquals(SubLabel.INPAINT, label)
    }

    @Test
    fun `bimodal tiles with resample trace is mixed`() {
        val scores = List(20) { if (it % 2 == 0) 0.9f else 0.1f }
        val t = Classifier.tilesFrom(scores)!!
        val label = Classifier.classify(
            Verdict.AI, Classifier.Signals(primary = 0.8f, npr = 0.62f, tiles = t)
        )
        assertEquals(SubLabel.MIXED, label)
    }

    @Test
    fun `pure gen without npr installed`() {
        val label = Classifier.classify(
            Verdict.AI, Classifier.Signals(primary = 0.88f, npr = null)
        )
        assertEquals(SubLabel.PURE_GEN, label)
    }

    @Test
    fun `diffuse gen with edit trace is mixed`() {
        val t = tiles(0.92f)
        val label = Classifier.classify(
            Verdict.AI, Classifier.Signals(primary = 0.9f, npr = 0.70f, tiles = t)
        )
        assertEquals(SubLabel.MIXED, label)
    }

    @Test
    fun `medium primary with trufor splice is edited`() {
        val label = Classifier.classify(
            Verdict.AI, Classifier.Signals(primary = 0.62f, trufor = 0.78f)
        )
        assertEquals(SubLabel.EDITED, label)
    }

    @Test
    fun `view spread alone can mark inpaint`() {
        val label = Classifier.classify(
            Verdict.AI, Classifier.Signals(primary = 0.70f, viewSpread = 1.6f)
        )
        assertEquals(SubLabel.INPAINT, label)
    }

    @Test
    fun `not found and uncertain map to none and unknown`() {
        assertEquals(SubLabel.NONE, Classifier.classify(Verdict.NOT_FOUND, Classifier.Signals(0.05f)))
        assertEquals(SubLabel.UNKNOWN, Classifier.classify(Verdict.UNCERTAIN, Classifier.Signals(0.55f)))
    }

    @Test
    fun `bimodality peaks at half split`() {
        assertEquals(1f, Classifier.bimodality(0.5f), 1e-6f)
        assertEquals(0f, Classifier.bimodality(0f), 1e-6f)
        assertEquals(0f, Classifier.bimodality(1f), 1e-6f)
    }
}
