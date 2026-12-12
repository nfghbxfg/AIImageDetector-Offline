package com.aidetector.offline.core

import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * 判定层回归测试：只依赖纯 Kotlin 逻辑，不加载 Android 运行时。
 * 重点覆盖"推理失败不得被当成确认非 AI"。
 */
class DecisionEngineTest {

    private val supports = listOf("lpx_swinv2", "mesmer", "nyuad_vitb", "nahrawy_swint")

    private fun out(id: String, p: Float, err: String? = null) = ModelOutput(
        modelId = id,
        aiProb = if (err == null) p else 0f,
        probs = floatArrayOf(p, 1f - p),
        ms = 1,
        error = err,
    )

    @Test
    fun `failed primary must not become not found`() {
        val d = DecisionEngine.decide(
            mapOf("openfake_swinv2" to out("openfake_swinv2", 0f, "OOM")),
            supports,
        )
        assertEquals(Verdict.UNCERTAIN, d.verdict)
    }

    @Test
    fun `strong primary with two supports is high pure gen`() {
        val d = DecisionEngine.decide(
            mapOf(
                "openfake_swinv2" to out("openfake_swinv2", 0.92f),
                "dinov2_deepfake" to out("dinov2_deepfake", 0.70f),
                "lpx_swinv2" to out("lpx_swinv2", 0.80f),
                "mesmer" to out("mesmer", 0.66f),
                "npr" to out("npr", 0.20f),
            ),
            supports,
        )
        assertEquals(Verdict.AI, d.verdict)
        assertEquals(Tier.HIGH, d.tier)
        assertEquals(SubLabel.PURE_GEN, d.label)
    }

    @Test
    fun `low primary with failed support stays not found`() {
        val d = DecisionEngine.decide(
            mapOf(
                "openfake_swinv2" to out("openfake_swinv2", 0.05f),
                "lpx_swinv2" to out("lpx_swinv2", 0f, "bad shape"),
            ),
            supports,
        )
        assertEquals(Verdict.NOT_FOUND, d.verdict)
    }

    @Test
    fun `very strong primary needs only one support for high`() {
        val d = DecisionEngine.decide(
            mapOf(
                "openfake_swinv2" to out("openfake_swinv2", 0.88f),
                "lpx_swinv2" to out("lpx_swinv2", 0.62f),
            ),
            supports,
        )
        assertEquals(Tier.HIGH, d.tier)
        assertEquals(Verdict.AI, d.verdict)
    }

    @Test
    fun `strong primary without support stays medium`() {
        val d = DecisionEngine.decide(
            mapOf("openfake_swinv2" to out("openfake_swinv2", 0.88f)),
            supports,
        )
        assertEquals(Tier.MEDIUM, d.tier)
    }

    @Test
    fun `missing primary falls back to lpx`() {
        val d = DecisionEngine.decide(
            mapOf(
                "lpx_swinv2" to out("lpx_swinv2", 0.85f),
                "mesmer" to out("mesmer", 0.70f),
            ),
            supports,
        )
        assertEquals(Verdict.AI, d.verdict)
        assertEquals("降级判定 · LPX 0.85", d.headlineDetail)
    }
}
