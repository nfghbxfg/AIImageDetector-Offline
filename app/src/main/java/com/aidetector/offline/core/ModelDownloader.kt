package com.aidetector.offline.core

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import kotlin.coroutines.coroutineContext

/**
 * 应用内模型下载：单流下载、断点续传、SHA-256 校验。
 * 只从 manifest 的 url 拉取，不依赖任何内置权重。
 */
object ModelDownloader {

    private const val CONNECT_TIMEOUT = 20_000
    private const val READ_TIMEOUT = 60_000
    private const val BUF = 256 * 1024

    /**
     * 下载并校验，返回最终文件；失败抛异常，.part 保留以便续传。
     *
     * 同一文件可能有两条链路：HF 镜像（url，国内快）与 HF 主站（urlHf）。
     * 镜像失败（超时/5xx/校验失败）后自动切主站重试；两者共用 .part，可在新源上续传。
     */
    suspend fun download(
        ctx: Context,
        spec: ModelSpec,
        onProgress: (Long, Long) -> Unit = { _, _ -> },
    ): File = withContext(Dispatchers.IO) {
        require(spec.canDownload) { "该模型没有可用的下载地址" }
        val sources = sourcesOf(spec)
        var last: Throwable? = null
        for ((sourceUrl, label) in sources) {
            try {
                return@withContext fetch(ctx, spec, sourceUrl, onProgress)
            } catch (c: kotlinx.coroutines.CancellationException) {
                throw c
            } catch (t: Throwable) {
                last = t
                // 记录已尝试的源，便于用户判断是网络问题还是文件问题
                lastErrorSources = "$label: ${t.message}"
            }
        }
        throw java.io.IOException(
            "下载失败（已尝试 ${sources.joinToString("/") { it.second }}）：${last?.message ?: "未知错误"}"
        )
    }

    /** 最近一次失败来源，供 UI 展示 */
    @Volatile
    var lastErrorSources: String = ""

    /**
     * 下载源候选：镜像优先（国内快），主站兜底。
     * 自制模型只有 GitHub 资产一条链路，返回值仍是单元素列表。
     */
    fun sourcesOf(spec: ModelSpec): List<Pair<String, String>> = buildList {
        if (spec.url.isNotBlank()) add(spec.url to "HF 镜像")
        if (spec.urlHf.isNotBlank() && spec.urlHf != spec.url) add(spec.urlHf to "HF 主站")
    }

    /** 从指定 URL 拉取（原单源实现），保留断点续传、大小与 SHA-256 校验 */
    private suspend fun fetch(
        ctx: Context,
        spec: ModelSpec,
        sourceUrl: String,
        onProgress: (Long, Long) -> Unit,
    ): File = withContext(Dispatchers.IO) {
        val dir = ModelRegistry.modelsDir(ctx)
        val dst = File(dir, spec.file)
        if (dst.exists() && dst.length() > 1024) {
            if (spec.sha256.isBlank() || sha256(dst).equals(spec.sha256, ignoreCase = true)) {
                return@withContext dst
            }
            dst.delete()
        }
        val tmp = File(dir, spec.file + ".part")

        // 上次已下载完但没来得及改名：直接校验后落盘，省一次全量下载
        if (tmp.exists() && spec.bytes > 0 && tmp.length() == spec.bytes) {
            if (spec.sha256.isBlank() ||
                sha256(tmp).equals(spec.sha256, ignoreCase = true)
            ) {
                if (dst.exists()) dst.delete()
                if (tmp.renameTo(dst)) return@withContext dst
            }
            tmp.delete()
        }
        // 残缺文件比目标还大（多半是清单大小过期），从零开始
        if (tmp.exists() && spec.bytes > 0 && tmp.length() > spec.bytes) tmp.delete()

        // 空间检查：至少留 200MB 余量
        val need = (spec.bytes - (if (tmp.exists()) tmp.length() else 0)).coerceAtLeast(0)
        if (need > 0 && dir.usableSpace in 1L until (need + 200L * 1024 * 1024)) {
            throw IOException("存储空间不足，还需约 ${need / 1048576} MB")
        }

        var conn: HttpURLConnection? = null
        try {
            var existing = if (tmp.exists()) tmp.length() else 0L
            conn = (URL(sourceUrl).openConnection() as HttpURLConnection).apply {
                connectTimeout = CONNECT_TIMEOUT
                readTimeout = READ_TIMEOUT
                instanceFollowRedirects = true
                setRequestProperty("User-Agent", "AIImageDetector/1.2 (Android)")
                setRequestProperty("Accept", "*/*")
                if (existing > 0) setRequestProperty("Range", "bytes=$existing-")
            }
            var code = conn.responseCode
            if (code == 416 && existing > 0) {           // 续传位置越界，重来
                tmp.delete(); existing = 0
                conn.disconnect()
                conn = (URL(sourceUrl).openConnection() as HttpURLConnection).apply {
                    connectTimeout = CONNECT_TIMEOUT
                    readTimeout = READ_TIMEOUT
                    instanceFollowRedirects = true
                    setRequestProperty("User-Agent", "AIImageDetector/1.2 (Android)")
                }
                code = conn.responseCode
            }
            if (code !in 200..299) throw IOException("HTTP $code")

            val append = code == 206 && existing > 0
            if (!append) existing = 0
            val contentLen = conn.contentLengthLong.coerceAtLeast(0)
            val total = if (contentLen > 0) existing + contentLen else spec.bytes

            conn.inputStream.use { ins ->
                FileOutputStream(tmp, append).use { out ->
                    val buf = ByteArray(BUF)
                    var done = existing
                    var lastCb = 0L
                    while (true) {
                        coroutineContext.ensureActive()
                        val n = ins.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        done += n
                        if (done - lastCb >= 1L * 1024 * 1024) {
                            onProgress(done, total)
                            lastCb = done
                        }
                    }
                    out.flush(); out.fd.sync()
                    onProgress(done, total)
                }
            }

            if (spec.bytes > 0 && tmp.length() != spec.bytes) {
                throw IOException("文件大小不符：${tmp.length()} / ${spec.bytes}")
            }
            if (spec.sha256.isNotBlank()) {
                val got = sha256(tmp)
                if (!got.equals(spec.sha256, ignoreCase = true)) {
                    tmp.delete()
                    throw IOException("SHA-256 校验失败，请重试或更换网络")
                }
            }
            if (dst.exists()) dst.delete()
            if (!tmp.renameTo(dst)) throw IOException("保存模型失败")
            dst
        } finally {
            conn?.disconnect()
        }
    }

    fun sha256(f: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        f.inputStream().use { ins ->
            val buf = ByteArray(1 shl 20)
            while (true) {
                val n = ins.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    fun pendingBytes(ctx: Context, spec: ModelSpec): Long {
        val tmp = File(ModelRegistry.modelsDir(ctx), spec.file + ".part")
        return if (tmp.exists()) tmp.length() else 0L
    }
}
