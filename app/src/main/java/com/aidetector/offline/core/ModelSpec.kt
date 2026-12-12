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
    val source: String,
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
                auc = o.optDouble("auc", 0.5),
                note = o.optString("note", ""),
                license = o.optString("license", ""),
                bytes = o.optLong("bytes", 0),
                sha256 = o.optString("sha256", ""),
                builtin = o.optBoolean("builtin", false),
                url = o.optString("url", ""),
                source = o.optString("source", if (o.optString("url", "").isNotBlank()) "http" else "none"),
            )
        }
    }
}
