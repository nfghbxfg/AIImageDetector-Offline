package com.aidetector.offline.core

/**
 * 文件元数据中的 AI 生成声明（纯逻辑，可单测）。
 *
 * 官方 mesmer.tools 会读取文件元数据中的 C2PA / IPTC "AI-generated" 标记作为信息性附注
 * （该站点功能未包含在其发布包内，这里按同一语义在 App 侧补全）。
 *
 * 扫描目标（不区分大小写的 ASCII 子串）：
 *  - C2PA / Content Credentials：JUMBF 容器（JPEG APP11 / PNG caBX 块）
 *  - IPTC Digital Source Type：trainedAlgorithmicMedia / compositeWithTrainedAlgorithmicMedia
 *  - XMP / EXIF 常见署名：GenerativeAI、AIGC、ai-generated、生成器名（Midjourney 等）
 *
 * 输出只作**信息性证据**，不参与判定：元数据可以剥离或伪造，缺失也不代表真实。
 */
object Metadata {

    data class Hit(val token: String, val family: String, val detail: String)

    data class Result(val hits: List<Hit>) {
        val found get() = hits.isNotEmpty()
        val families get() = hits.map { it.family }.distinct()
    }

    /** 命中优先级列表：先精确，后泛化 */
    private val TOKENS: List<Triple<String, String, String>> = listOf(
        Triple("c2pa", "C2PA", "C2PA 内容凭证（JUMBF 容器）"),
        Triple("contentcredentials", "C2PA", "Adobe Content Credentials 声明"),
        Triple("jumbf", "C2PA", "JUMBF 元数据容器"),
        Triple("compositewithtrainedalgorithmicmedia", "IPTC", "IPTC 数字来源：合成训练算法媒体"),
        Triple("trainedalgorithmicmedia", "IPTC", "IPTC 数字来源：训练算法媒体"),
        Triple("digitalSourceType", "IPTC", "IPTC Digital Source Type 字段"),
        Triple("generativeai", "XMP", "XMP GenerativeAI 标记"),
        Triple("xmpgid", "XMP", "XMP 文档 ID"),
        Triple("aigc", "通用", "AIGC 标记"),
        Triple("ai-generated", "通用", "AI generated 声明"),
        Triple("midjourney", "生成器", "生成器署名：Midjourney"),
        Triple("stablediffusion", "生成器", "生成器署名：Stable Diffusion"),
        Triple("comfyui", "生成器", "生成器署名：ComfyUI"),
        Triple("adobefirefly", "生成器", "生成器署名：Adobe Firefly"),
        Triple("dall-e", "生成器", "生成器署名：DALL·E"),
        Triple("flux.1", "生成器", "生成器署名：FLUX.1"),
    )

    /** 读取上限：C2PA/EXIF/XMP 都在文件头部或尾部，超出部分不扫 */
    private const val HEAD = 4L * 1024 * 1024
    private const val TAIL = 1L * 1024 * 1024

    fun scan(bytes: ByteArray): Result {
        val text = toAscii(bytes)
        val hits = ArrayList<Hit>()
        for ((token, family, detail) in TOKENS) {
            val t = token.lowercase()
            if (containsAscii(text, t)) hits += Hit(token, family, detail)
        }
        return Result(hits)
    }

    /** 分块流式扫描：只取头尾窗口，避免大文件整读进内存 */
    fun scanStream(read: (offset: Long, length: Int) -> ByteArray, totalSize: Long): Result {
        if (totalSize <= 0L) {
            // provider 不返回长度时不能退化成"读 0 字节"，否则元数据功能静默失效
            return scan(read(0, HEAD.toInt()))
        }
        val headLen = kotlin.math.min(HEAD, totalSize).toInt()
        val head = read(0, headLen)
        if (totalSize <= HEAD + 1024) return scan(head)
        val tailLen = kotlin.math.min(TAIL, kotlin.math.max(totalSize - HEAD, 0L)).toInt()
        val tail = read(totalSize - tailLen, tailLen)
        val merged = ByteArray(head.size + tail.size)
        System.arraycopy(head, 0, merged, 0, head.size)
        System.arraycopy(tail, 0, merged, head.size, tail.size)
        return scan(merged)
    }

    /**
     * bytes -> 单字节映射字符串（ISO-8859-1，每字节一个 char，无损、无多字节歧义），
     * 并把 >0x7F 的字节折叠为 0x20，避免 UTF-8 尾随字节拼出伪命中。
     */
    private fun toAscii(bytes: ByteArray): String {
        val sb = StringBuilder(bytes.size)
        for (b in bytes) {
            val v = b.toInt() and 0xFF
            sb.append(if (v in 0x20..0x7E) v.toChar() else ' ')
        }
        return sb.toString()
    }

    /** 对已折叠的 ASCII 文本做大小写不敏感包含检查 */
    private fun containsAscii(text: String, lowerToken: String): Boolean {
        var i = text.indexOf(lowerToken, ignoreCase = true)
        return i >= 0
    }

    /** 供 UI 使用的一句话摘要 */
    fun summarize(r: Result): String? {
        if (!r.found) return null
        val head = r.hits.joinToString("、") { it.token }
        return "元数据含 AI 生成相关声明：${head}（${r.families.joinToString("/")}）"
    }
}
