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

    /** 下载并校验，返回最终文件；失败抛异常，.part 保留以便续传 */
    suspend fun download(
        ctx: Context,
        spec: ModelSpec,
        onProgress: (Long, Long) -> Unit = { _, _ -> },
    ): File = withContext(Dispatchers.IO) {
        require(spec.canDownload) { "该模型没有可用的下载地址" }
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
            conn = (URL(spec.url).openConnection() as HttpURLConnection).apply {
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
                conn = (URL(spec.url).openConnection() as HttpURLConnection).apply {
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
