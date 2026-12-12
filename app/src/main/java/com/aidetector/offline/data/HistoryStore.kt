package com.aidetector.offline.data

import android.content.Context
import android.graphics.Bitmap
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID

data class HistoryEntry(
    val id: String,
    val time: Long,
    val fileName: String,
    val mode: String,
    val verdict: String,
    val tier: String,
    val label: String,
    val detail: String,
    val scores: Map<String, Float>,
) {
    fun timeText(): String = SimpleDateFormat("MM-dd HH:mm", Locale.CHINA).format(Date(time))
}

class HistoryStore(private val ctx: Context) {

    private val file get() = File(ctx.filesDir, "history.json")
    private val thumbDir get() = File(ctx.filesDir, "thumbs").apply { if (!exists()) mkdirs() }

    fun thumbFile(id: String) = File(thumbDir, "$id.jpg")

    fun load(): List<HistoryEntry> {
        if (!file.exists()) return emptyList()
        return runCatching {
            val arr = JSONArray(file.readText())
            // 单条损坏不拖垮整个历史
            (0 until arr.length()).mapNotNull { i ->
                runCatching {
                    val o = arr.getJSONObject(i)
                    val sc = o.optJSONObject("scores")
                    val map = mutableMapOf<String, Float>()
                    sc?.keys()?.forEach { k -> map[k] = sc.getDouble(k).toFloat() }
                    HistoryEntry(
                        id = o.getString("id"),
                        time = o.getLong("time"),
                        fileName = o.optString("fileName"),
                        mode = o.optString("mode"),
                        verdict = o.optString("verdict"),
                        tier = o.optString("tier"),
                        label = o.optString("label"),
                        detail = o.optString("detail"),
                        scores = map,
                    )
                }.getOrNull()
            }
        }.getOrDefault(emptyList())
    }

    fun saveThumb(id: String, bmp: Bitmap) {
        runCatching {
            val w = 320
            val h = (bmp.height.toFloat() / bmp.width * w).toInt().coerceAtLeast(1)
            val small = Bitmap.createScaledBitmap(bmp, w, h, true)
            thumbFile(id).outputStream().use { out ->
                small.compress(Bitmap.CompressFormat.JPEG, 82, out)
            }
            if (small !== bmp) small.recycle()
        }
    }

    fun add(entry: HistoryEntry) {
        val list = load().toMutableList()
        list.add(0, entry)
        while (list.size > 200) {
            val removed = list.removeAt(list.size - 1)
            thumbFile(removed.id).delete()
        }
        persist(list)
    }

    fun delete(id: String) {
        val list = load().filterNot { it.id == id }
        thumbFile(id).delete()
        persist(list)
    }

    fun clear() {
        load().forEach { thumbFile(it.id).delete() }
        persist(emptyList())
    }

    private fun persist(list: List<HistoryEntry>) {
        val arr = JSONArray()
        list.forEach { e ->
            val o = JSONObject()
            o.put("id", e.id)
            o.put("time", e.time)
            o.put("fileName", e.fileName)
            o.put("mode", e.mode)
            o.put("verdict", e.verdict)
            o.put("tier", e.tier)
            o.put("label", e.label)
            o.put("detail", e.detail)
            val sc = JSONObject()
            e.scores.forEach { (k, v) -> sc.put(k, v.toDouble()) }
            o.put("scores", sc)
            arr.put(o)
        }
        // 先写临时文件再原子替换，避免写入中断把整个历史文件截断
        val tmp = File(ctx.filesDir, "history.json.tmp")
        tmp.writeText(arr.toString())
        if (!tmp.renameTo(file)) {
            file.delete()
            if (!tmp.renameTo(file)) {
                tmp.copyTo(file, overwrite = true)
                tmp.delete()
            }
        }
    }

    fun newId(): String = UUID.randomUUID().toString().take(8)
}
