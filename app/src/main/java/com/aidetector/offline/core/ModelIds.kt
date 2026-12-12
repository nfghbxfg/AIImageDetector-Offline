package com.aidetector.offline.core

/** 模型 id 常量（与 manifest.json 对应） */
object ModelIds {
    /** 主判据 */
    const val PRIMARY = "openfake_swinv2"
    /** 难例补充 */
    const val HARD = "dinov2_deepfake"
    /** 标准模式的佐证（Mesmer 见专项模式，默认不加载） */
    val SUPPORTS = listOf("lpx_swinv2", "mesmer", "nyuad_vitb", "nahrawy_swint")
}
