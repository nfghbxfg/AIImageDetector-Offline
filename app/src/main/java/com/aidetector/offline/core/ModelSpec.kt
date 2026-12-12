package com.aidetector.offline.core

import org.json.JSONArray
import org.json.JSONObject

data class ModelSpec(
    val id: String,
    val name: String,
    val role: String,
    val group: String,
    val file: String,
    val inputName: String,
    val inputSize: Int,
    val resize: String,
    val mean: FloatArray,
    val std: FloatArray,
    val output: String,
    val aiIndex: List<Int>,
    val auc: Double,
    val note: String,
    val license: String,
    val bytes: Long,
    val sha256: String,
    val builtin: Boolean,
    val url: String,
    /** 同一文件的 Hugging Face 主站直链；镜像不可用时回退（自制模型为空） */
    val urlHf: String = "",
    val source: String,
    /** 反向模型：输出的是"像真"概率，需 1-p 归一化到 AI 方向 */
    val flip: Boolean = false,
    /** 是否参与组合投票；恒定高分或 AUC≈0.5 的模型只展示不投票 */
    val vote: Boolean = true,
) {
    /** http：应用内下载；import：需本地导入；composite：由多个组件组成；retired：已退役；none：无可用源 */
    val canDownload get() = source == "http" && url.isNotBlank()
    val needImport get() = source == "import"
    val isComposite get() = source == "composite"
    val isRetired get() = role == "retired"
    val unavailable get() = source == "none"

    val isPrimary get() = role == "primary"
    val isSupport get() = role.startsWith("support")
    val isFace get() = role == "face"
    val isReverse get() = role == "reverse"
    val isEvidence get() = role.startsWith("forensic")

    companion object {
        fun fromJson(o: JSONObject): ModelSpec {
            fun arr(name: String): FloatArray {
                val a = o.optJSONArray(name) ?: JSONArray()
                return FloatArray(a.length()) { a.getDouble(it).toFloat() }
            }
            val idx = o.optJSONArray("aiIndex") ?: JSONArray()
            val auc = o.optDouble("auc", 0.5)
            return ModelSpec(
                id = o.getString("id"),
                name = o.getString("name"),
                role = o.optString("role", "compare"),
                group = o.optString("group", "extended"),
                file = o.getString("file"),
                inputName = o.optString("inputName", "pixel_values"),
                inputSize = o.optInt("inputSize", 224),
                resize = o.optString("resize", "stretch"),
                mean = arr("mean"),
                std = arr("std"),
                output = o.optString("output", "softmax"),
                aiIndex = List(idx.length()) { idx.getInt(it) },
                auc = auc,
                note = o.optString("note", ""),
                license = o.optString("license", ""),
                bytes = o.optLong("bytes", 0),
                sha256 = o.optString("sha256", ""),
                builtin = o.optBoolean("builtin", false),
                url = o.optString("url", ""),
                urlHf = o.optString("urlHf", ""),
                source = o.optString("source", if (o.optString("url", "").isNotBlank()) "http" else "none"),
                // 清单未显式声明时按 AUC 推导：明显低于 0.5 视为反向，≈0.5 不投票
                flip = o.optBoolean("flip", auc in 0.01..0.48),
                vote = o.optBoolean("vote", auc >= 0.54),
            )
        }
    }
}
