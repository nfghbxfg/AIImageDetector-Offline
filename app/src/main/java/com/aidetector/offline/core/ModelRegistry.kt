package com.aidetector.offline.core

import android.content.Context
import org.json.JSONObject
import java.io.File

/**
 * 模型注册表：从 assets/manifest.json 读取 20 条契约，
 * 并合并用户导入到 filesDir/models 的扩展模型。
 */
class ModelRegistry(private val ctx: Context) {

    val models = mutableListOf<ModelSpec>()
    private val byId = mutableMapOf<String, ModelSpec>()

    fun load() {
        models.clear(); byId.clear()
        val text = ctx.assets.open("manifest.json").bufferedReader().use { it.readText() }
        val root = JSONObject(text)
        val arr = root.getJSONArray("models")
        for (i in 0 until arr.length()) {
            val spec = ModelSpec.fromJson(arr.getJSONObject(i))
            models += spec
            byId[spec.id] = spec
        }
    }

    fun get(id: String): ModelSpec? = byId[id]

    fun fileFor(spec: ModelSpec): File = File(modelsDir(ctx), spec.file)

    /** 模型文件是否就绪；composite 需要其全部组件文件都在 */
    fun isReady(spec: ModelSpec): Boolean {
        if (spec.isComposite) {
            val ids = listOf("mesmer_pel", "mesmer_peg_a", "mesmer_peg_b",
                "mesmer_peg_c", "mesmer_peg_d", "mesmer_head")
            return ids.all { id ->
                val c = byId[id]?.let { fileFor(it) } ?: return false
                c.exists() && c.length() > 1024
            }
        }
        val f = fileFor(spec)
        return f.exists() && f.length() > 1024
    }

    fun readyModels(): List<ModelSpec> = models.filter { isReady(it) }

    /** 角色查询 */
    fun primary(): ModelSpec? = models.firstOrNull { it.id == DEFAULT_PRIMARY }
    fun hardSupport(): ModelSpec? = models.firstOrNull { it.id == DEFAULT_HARD }
    fun supports(): List<ModelSpec> = SUPPORT_IDS.mapNotNull { byId[it] }
    fun evidence(): List<ModelSpec> = models.filter { it.isEvidence }

    /** 已退役模型：仅在本地文件仍在时显示，供用户删除；删除后不再出现在列表 */
    fun visibleModels(): List<ModelSpec> = models.filter { spec ->
        if (spec.role != "retired") true else File(modelsDir(ctx), spec.file).exists()
    }

    companion object {
        // 当前主判据与难例补充（见 17 号文档）
        const val DEFAULT_PRIMARY = "openfake_swinv2"
        const val DEFAULT_HARD = "dinov2_deepfake"
        val SUPPORT_IDS = listOf("lpx_swinv2", "mesmer", "nyuad_vitb", "nahrawy_swint")

        fun modelsDir(ctx: Context): File {
            val d = File(ctx.filesDir, "models")
            if (!d.exists()) d.mkdirs()
            return d
        }
    }
}
