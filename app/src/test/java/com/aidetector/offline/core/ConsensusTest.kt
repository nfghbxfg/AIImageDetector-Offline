package com.aidetector.offline.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** 组合共识：反向模型翻转、无信息模型剔除、单模型不夸大置信度 */
class ConsensusTest {

    private fun spec(id: String, auc: Double, flip: Boolean = false, vote: Boolean = true) = ModelSpec(
        id = id, name = id, role = "compare-only", group = "extended", file = "$id.onnx",
        inputName = "input", inputSize = 224, resize = "stretch",
        mean = floatArrayOf(0f, 0f, 0f), std = floatArrayOf(1f, 1f, 1f),
        output = "softmax", aiIndex = listOf(0), auc = auc, note = "", license = "",
        bytes = 0, sha256 = "", builtin = false, url = "", source = "none",
        flip = flip, vote = vote,
    )

    private fun out(id: String, p: Float) = ModelOutput(id, p, floatArrayOf(p, 1f - p), 1)

    @Test
    fun `no information model is excluded from voting`() {
        val s = spec("resnet50", 0.499, vote = false)
        val usable = Consensus.usable(listOf(s), mapOf("resnet50" to out("resnet50", 0.99f)))
        assertTrue(usable.isEmpty())
    }

    @Test
    fun `weight follows margin over chance`() {
        assertEquals(0f, Consensus.weight(0.5), 1e-6f)
        assertEquals(1f, Consensus.weight(0.75), 1e-6f)
        // 反向模型按翻转后的 AUC 计权
        assertEquals(Consensus.weight(0.689), Consensus.weight(0.311), 1e-6f)
    }

    @Test
    fun `two agreeing models give ai`() {
        val a = spec("a", 0.70)
        val b = spec("b", 0.68)
        val r = Consensus.decide(listOf(a to 0.9f, b to 0.8f))
        assertEquals(Verdict.AI, r.verdict)
        assertEquals(Tier.MEDIUM, r.tier)
    }

    @Test
    fun `one model with moderate score is uncertain`() {
        val a = spec("convnext_t", 0.554)
        val r = Consensus.decide(listOf(a to 0.70f))
        assertEquals(Verdict.UNCERTAIN, r.verdict)
    }

    @Test
    fun `one model with extreme score can still conclude`() {
        val a = spec("convnext_t", 0.554)
        val r = Consensus.decide(listOf(a to 0.88f))
        assertEquals(Verdict.AI, r.verdict)
    }

    @Test
    fun `disagreeing models stay uncertain`() {
        val a = spec("a", 0.70)
        val b = spec("b", 0.66)
        val r = Consensus.decide(listOf(a to 0.9f, b to 0.1f))
        assertEquals(Verdict.UNCERTAIN, r.verdict)
    }

    @Test
    fun `all low gives not found`() {
        val a = spec("a", 0.70)
        val b = spec("b", 0.66)
        val r = Consensus.decide(listOf(a to 0.08f, b to 0.12f))
        assertEquals(Verdict.NOT_FOUND, r.verdict)
    }
}
