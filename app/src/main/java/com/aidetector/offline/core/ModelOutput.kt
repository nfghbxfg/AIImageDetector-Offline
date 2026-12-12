package com.aidetector.offline.core

data class ModelOutput(
    val modelId: String,
    val aiProb: Float,
    val probs: FloatArray,
    val ms: Long,
    val error: String? = null,
    /** 反向模型已做 1-p 归一化，UI 需要标注 */
    val flipped: Boolean = false,
) {
    val ok get() = error == null
}
