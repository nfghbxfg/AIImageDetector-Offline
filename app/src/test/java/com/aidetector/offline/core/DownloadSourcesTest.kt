package com.aidetector.offline.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** 双源下载：镜像优先、主站兜底；自制模型单链路 */
class DownloadSourcesTest {

    private fun spec(
        url: String,
        urlHf: String = "",
    ) = ModelSpec(
        id = "m", name = "m", role = "compare-only", group = "extended", file = "m.onnx",
        inputName = "input", inputSize = 224, resize = "stretch",
        mean = floatArrayOf(0f, 0f, 0f), std = floatArrayOf(1f, 1f, 1f),
        output = "softmax", aiIndex = listOf(0), auc = 0.6, note = "", license = "",
        bytes = 1, sha256 = "", builtin = false,
        url = url, urlHf = urlHf, source = "http",
    )

    @Test
    fun `mirror first then site`() {
        val s = spec(
            "https://hf-mirror.com/a/b/resolve/main/m.onnx",
            "https://huggingface.co/a/b/resolve/main/m.onnx",
        )
        val src = ModelDownloader.sourcesOf(s)
        assertEquals(2, src.size)
        assertEquals("HF 镜像", src[0].second)
        assertEquals("HF 主站", src[1].second)
        assertTrue(src[1].first.startsWith("https://huggingface.co/"))
    }

    @Test
    fun `github asset has single source`() {
        val s = spec("https://github.com/o/r/releases/download/models/m.onnx")
        assertEquals(1, ModelDownloader.sourcesOf(s).size)
    }

    @Test
    fun `identical urls are deduplicated`() {
        val u = "https://huggingface.co/a/b/resolve/main/m.onnx"
        assertEquals(1, ModelDownloader.sourcesOf(spec(u, u)).size)
    }

    @Test
    fun `blank urls yield no candidate`() {
        assertTrue(ModelDownloader.sourcesOf(spec("")).isEmpty())
    }

    @Test
    fun `spec parses urlHf from manifest json`() {
        val json = org.json.JSONObject(
            """{"id":"x","name":"x","file":"x.onnx","url":"https://hf-mirror.com/x",
                "urlHf":"https://huggingface.co/x","source":"http","auc":0.6}"""
        )
        val s = ModelSpec.fromJson(json)
        assertEquals("https://huggingface.co/x", s.urlHf)
        assertEquals("https://hf-mirror.com/x", s.url)
    }
}
