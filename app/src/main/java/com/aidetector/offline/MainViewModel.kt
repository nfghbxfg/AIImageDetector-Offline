package com.aidetector.offline

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.aidetector.offline.core.*
import com.aidetector.offline.data.HistoryEntry
import com.aidetector.offline.data.HistoryStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

data class UiState(
    val tab: Int = 0,
    val models: List<ModelSpec> = emptyList(),
    val readyIds: Set<String> = emptySet(),
    val preparing: Boolean = true,
    val prepareLabel: String = "正在准备模型…",
    val prepareProgress: Float = 0f,
    val image: Bitmap? = null,
    val imageName: String = "",
    val mode: ScanMode = ScanMode.STANDARD,
    val scanning: Boolean = false,
    val scanStep: String = "",
    val result: ScanResult? = null,
    val history: List<HistoryEntry> = emptyList(),
    val compareSelected: Set<String> = emptySet(),
    val compareResults: List<ModelOutput> = emptyList(),
    val message: String? = null,
    val downloads: Map<String, Float> = emptyMap(),   // id -> 0..1
    val importing: Boolean = false,
    /** 文件元数据中的 AI 生成声明（C2PA/IPTC/XMP），信息性证据 */
    val metaEvidence: List<EvidenceItem> = emptyList(),
)

class MainViewModel(app: Application) : AndroidViewModel(app) {

    private val ctx = app.applicationContext
    val registry = ModelRegistry(ctx)
    val ort = OrtEngine(ctx)
    private val history = HistoryStore(ctx)
    private val scanEngine = ScanEngine(ctx, registry, ort)

    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state.asStateFlow()
    private val downloadJobs = mutableMapOf<String, Job>()
    private val lastProgress = java.util.concurrent.ConcurrentHashMap<String, Float>()

    init {
        viewModelScope.launch {
            try {
                registry.load()
                val hist = withContext(Dispatchers.IO) { history.load() }
                refresh(history = hist, preparing = false)
            } catch (t: Throwable) {
                _state.value = _state.value.copy(
                    preparing = false,
                    message = "模型清单加载失败：${t.message}"
                )
            }
        }
    }

    /** 同步模型清单与就绪集合，避免 UI 每次重组都做文件 stat */
    private fun refresh(
        history: List<HistoryEntry> = _state.value.history,
        preparing: Boolean = _state.value.preparing,
    ) {
        val ready = registry.readyModels().map { it.id }.toSet()
        _state.value = _state.value.copy(
            models = registry.visibleModels(),
            readyIds = ready,
            history = history,
            preparing = preparing,
        )
    }

    fun setTab(i: Int) { _state.value = _state.value.copy(tab = i) }

    fun pickImage(uri: Uri) {
        if (_state.value.scanning) {
            _state.value = _state.value.copy(message = "检测进行中，请完成后再更换图片")
            return
        }
        viewModelScope.launch {
            try {
                val bmp = withContext(Dispatchers.IO) { ImagePipeline.load(ctx, uri) }
                val name = queryName(uri)
                val size = querySize(uri)
                val meta = scanMetaStream({ off, len -> readUriRange(uri, off, len) }, size)
                _state.value = _state.value.copy(image = bmp, imageName = name, result = null, metaEvidence = meta)
            } catch (t: Throwable) {
                _state.value = _state.value.copy(message = "图片读取失败：${t.message}")
            }
        }
    }

    fun loadImageFile(f: File) {
        if (_state.value.scanning) return
        viewModelScope.launch {
            try {
                val bmp = withContext(Dispatchers.IO) { ImagePipeline.load(f) }
                val meta = scanMetaStream({ off, len -> readFileRange(f, off, len) }, f.length())
                _state.value = _state.value.copy(image = bmp, imageName = f.name, result = null, metaEvidence = meta)
            } catch (t: Throwable) {
                _state.value = _state.value.copy(message = "图片读取失败：${t.message}")
            }
        }
    }

    /**
     * 元数据 AI 声明扫描（C2PA/JUMBF/IPTC DigitalSourceType/XMP/生成器署名）。
     * 只作信息性证据：声明可被剥离或伪造，缺失也不代表真实。
     */
    private suspend fun scanMetaStream(read: (Long, Int) -> ByteArray, totalSize: Long): List<EvidenceItem> =
        withContext(Dispatchers.IO) {
            runCatching {
                val r = Metadata.scanStream(read, totalSize)
                if (!r.found) emptyList()
                // found 时 summarize 必非空
                else listOf(EvidenceItem("元数据声明", Metadata.summarize(r) ?: "", true))
            }.getOrDefault(emptyList())
        }

    /** 分块读取（头 4MB + 尾 1MB 窗口由 Metadata 定义；此处整读上限 12MB） */
    private fun readUriRange(uri: Uri, offset: Long, length: Int): ByteArray {
        ctx.contentResolver.openInputStream(uri)?.use { ins ->
            if (offset > 0) skipFully(ins, offset)
            return readUpTo(ins, length)
        } ?: return ByteArray(0)
    }

    private fun readFileRange(f: File, offset: Long, length: Int): ByteArray =
        f.inputStream().use { ins ->
            if (offset > 0) skipFully(ins, offset)
            readUpTo(ins, length)
        }

    private fun readUpTo(ins: java.io.InputStream, max: Int): ByteArray {
        val buf = ByteArray(max)
        var off = 0
        while (off < buf.size) {
            val n = ins.read(buf, off, buf.size - off)
            if (n < 0) break
            off += n
        }
        return if (off == buf.size) buf else buf.copyOf(off)
    }

    private fun skipFully(ins: java.io.InputStream, n: Long) {
        var remain = n
        val scratch = ByteArray(64 * 1024)
        while (remain > 0) {
            val skipped = ins.skip(remain)
            if (skipped > 0) { remain -= skipped; continue }
            // skip 返回 0 时退化为读丢弃
            val chunk = minOf(scratch.size.toLong(), remain).toInt()
            val got = ins.read(scratch, 0, chunk)
            if (got < 0) break
            remain -= got
        }
    }

    fun setMode(m: ScanMode) { _state.value = _state.value.copy(mode = m) }

    fun scan() {
        val s = _state.value
        val bmp = s.image ?: return
        if (s.scanning) return
        if (s.mode == ScanMode.COMPARE || s.mode == ScanMode.CUSTOM) {
            _state.value = _state.value.copy(
                message = "该模式请在「对比」页使用：勾选模型后运行对比"
            )
            return
        }
        val mode = s.mode
        val name = s.imageName
        viewModelScope.launch {
            _state.value = _state.value.copy(scanning = true, scanStep = "准备中", result = null)
            try {
                val metaEv = _state.value.metaEvidence
                val res = scanEngine.scan(
                    mode, bmp,
                    onStep = { step, i, n -> _state.value = _state.value.copy(scanStep = "$step ($i/$n)") },
                    metaEvidence = metaEv,
                )
                val id = history.newId()
                // 历史写盘失败不应吞掉本次检测结果
                val hist = runCatching {
                    withContext(Dispatchers.IO) {
                        history.saveThumb(id, bmp)
                        history.add(
                            HistoryEntry(
                                id = id, time = System.currentTimeMillis(), fileName = name,
                                mode = mode.cn, verdict = res.decision.verdict.cn,
                                tier = res.decision.tier.cn, label = res.decision.label.cn,
                                detail = res.decision.headlineDetail, scores = res.decision.scores,
                            )
                        )
                        history.load()
                    }
                }.getOrElse { _state.value.history }
                _state.value = _state.value.copy(
                    scanning = false, result = res, history = hist, scanStep = ""
                )
                // Mesmer 局部热点异步补齐：先出结论，再在图中画框
                if (res.boxesPending && mode == ScanMode.MESMER) {
                    viewModelScope.launch {
                        val r = runCatching { scanEngine.mesmerHotspots(bmp) }.getOrNull()
                        val cur = _state.value.result ?: return@launch
                        if (r == null) {
                            _state.value = _state.value.copy(result = cur.copy(boxesPending = false))
                            return@launch
                        }
                        val (boxes, ev, summary) = r
                        _state.value = _state.value.copy(
                            result = cur.copy(
                                boxes = boxes,
                                boxesPending = false,
                                forensics = cur.forensics + ev,
                                decision = refineLabel(cur.decision, summary),
                            )
                        )
                    }
                }
            } catch (t: Throwable) {
                _state.value = _state.value.copy(
                    scanning = false, scanStep = "", message = "检测失败：${t.message}"
                )
            }
        }
    }

    /**
     * 异步热点完成后补一次分类：只在原结论为"类型未定"且热点呈"局部高、整体不高"时升级为局部重绘。
     * 不改变方向（verdict/tier），避免结论在用户眼前跳动。
     */
    private fun refineLabel(d: Decision, tiles: Classifier.Tiles?): Decision {
        if (d.label != SubLabel.UNKNOWN || tiles == null || !tiles.usable) return d
        val primary = d.scores["mesmer"] ?: 0f
        val s = Classifier.Signals(primary = primary, tiles = tiles)
        if (!s.localOnly) return d
        return d.copy(
            label = SubLabel.INPAINT,
            evidence = d.evidence + EvidenceItem(
                "分类更新",
                "局部热点显示少数窗口明显偏高、整体分数不高，归为「AI 局部重绘」",
                true
            )
        )
    }

    fun toggleCompare(id: String) {
        val cur = _state.value.compareSelected.toMutableSet()
        if (!cur.add(id)) cur.remove(id)
        _state.value = _state.value.copy(compareSelected = cur)
    }

    fun runCompare() {
        val s = _state.value
        if (s.scanning) return
        val bmp = s.image ?: run {
            _state.value = _state.value.copy(message = "请先选择图片"); return
        }
        if (s.compareSelected.isEmpty()) {
            _state.value = _state.value.copy(message = "请至少选择一个模型"); return
        }
        viewModelScope.launch {
            _state.value = _state.value.copy(scanning = true, scanStep = "对比中", compareResults = emptyList())
            val outs = mutableListOf<ModelOutput>()
            try {
                s.compareSelected.forEachIndexed { i, id ->
                    val spec = registry.get(id) ?: return@forEachIndexed
                    _state.value = _state.value.copy(scanStep = "${spec.name} (${i + 1}/${s.compareSelected.size})")
                    val cap = if (id == "npr") 1280 else 0
                    val out = ort.run(spec, bmp, cap)
                    // 对比页也给出 AI 方向分，否则反向模型会看起来"总说真"；
                    // 统一走 Consensus.orient，避免压扁多类 probs（3 类模型的归因依赖原索引）
                    outs += Consensus.orient(spec, out)
                }
                _state.value = _state.value.copy(scanning = false, compareResults = outs, scanStep = "")
            } catch (t: Throwable) {
                _state.value = _state.value.copy(
                    scanning = false, scanStep = "", compareResults = outs,
                    message = "对比中断：${t.message}"
                )
            }
        }
    }

    fun downloadModel(id: String) {
        val spec = registry.get(id) ?: return
        if (!spec.canDownload) {
            _state.value = _state.value.copy(message = "${spec.name} 没有可用的下载地址")
            return
        }
        if (downloadJobs[id]?.isActive == true) return
        lastProgress[id] = 0f
        val job = viewModelScope.launch(start = kotlinx.coroutines.CoroutineStart.LAZY) {
            val self = kotlinx.coroutines.currentCoroutineContext()[Job]
            _state.value = _state.value.copy(downloads = _state.value.downloads + (id to 0f))
            try {
                ModelDownloader.download(ctx, spec) { done, total ->
                    val p = if (total > 0) (done.toFloat() / total).coerceIn(0f, 1f) else 0f
                    // 每 1% 才刷新一次，避免每 MB 触发整页重组
                    if (p >= 1f || p - (lastProgress[id] ?: 0f) >= 0.01f) {
                        lastProgress[id] = p
                        _state.update { it.copy(downloads = it.downloads + (id to p)) }
                    }
                }
                ort.release(id)   // 清除历史失败缓存，确保新文件能加载
                lastProgress.remove(id)
                refresh()
                _state.value = _state.value.copy(
                    downloads = _state.value.downloads - id,
                    message = "${spec.name} 下载完成并通过校验",
                )
            } catch (c: kotlinx.coroutines.CancellationException) {
                lastProgress.remove(id)
                _state.value = _state.value.copy(
                    downloads = _state.value.downloads - id,
                    message = "已暂停 ${spec.name}，已保留断点",
                )
                throw c
            } catch (t: Throwable) {
                lastProgress.remove(id)
                val detail = if (ModelDownloader.lastErrorSources.isNotBlank())
                    "（${ModelDownloader.lastErrorSources}）" else ""
                _state.value = _state.value.copy(
                    downloads = _state.value.downloads - id,
                    message = "${spec.name} 下载失败：${t.message} $detail".trim(),
                )
            } finally {
                // 只清理自己，避免取消后立刻重下时旧任务把新任务从表中删掉
                if (downloadJobs[id] === self) downloadJobs.remove(id)
            }
        }
        downloadJobs[id] = job
        job.start()
    }

    fun cancelDownload(id: String) {
        downloadJobs.remove(id)?.cancel()
        lastProgress.remove(id)
        _state.value = _state.value.copy(downloads = _state.value.downloads - id)
    }

    fun importModel(uri: Uri) {
        if (_state.value.importing) return
        viewModelScope.launch {
            val raw = queryName(uri)
            // 只取文件名，阻断 ../ 路径穿越
            val name = File(raw).name.ifBlank { "model_${System.currentTimeMillis()}.onnx" }
            if (!name.endsWith(".onnx", ignoreCase = true)) {
                _state.value = _state.value.copy(message = "请选择 .onnx 模型文件（当前：$name）")
                return@launch
            }
            val dir = ModelRegistry.modelsDir(ctx)
            val target = File(dir, name)
            val tmp = File(dir, "$name.importing")
            _state.value = _state.value.copy(importing = true)
            try {
                withContext(Dispatchers.IO) {
                    ctx.contentResolver.openInputStream(uri)?.use { ins ->
                        tmp.outputStream().use { out -> ins.copyTo(out) }
                    } ?: throw IllegalStateException("无法读取所选文件")
                }
                if (tmp.length() <= 1024) throw IllegalStateException("文件为空或不是有效的 ONNX 模型")
                val spec = registry.models.firstOrNull { it.file == name }
                spec?.let { ort.release(it.id) }   // 先关闭旧会话，避免覆盖正在使用的文件
                // Linux 上 rename 可原子替换；失败再退化为删除后重命名
                if (!tmp.renameTo(target)) {
                    target.delete()
                    if (!tmp.renameTo(target)) throw IllegalStateException("保存模型失败")
                }
                val msg = when {
                    spec == null -> "已放入模型目录，但不在清单内：$name"
                    spec.sha256.isBlank() -> "已导入 $name"
                    withContext(Dispatchers.IO) { ModelDownloader.sha256(target) }
                        .equals(spec.sha256, ignoreCase = true) -> "已导入 $name，校验通过"
                    else -> "已导入 $name，但 SHA-256 与清单不符，可能版本不同"
                }
                refresh()
                _state.value = _state.value.copy(importing = false, message = msg)
            } catch (t: Throwable) {
                tmp.delete()
                _state.value = _state.value.copy(importing = false, message = "导入失败：${t.message}")
            }
        }
    }

    fun deleteModel(id: String) {
        val spec = registry.get(id) ?: return
        cancelDownload(id)
        ort.release(id)
        ModelInstaller.delete(ctx, spec)
        refresh()
        _state.value = _state.value.copy(
            message = "已删除 ${spec.name}",
            compareSelected = _state.value.compareSelected - id,
        )
    }

    fun deleteHistory(id: String) {
        viewModelScope.launch {
            val hist = withContext(Dispatchers.IO) {
                history.delete(id)
                history.load()
            }
            _state.value = _state.value.copy(history = hist)
        }
    }

    fun clearHistory() {
        viewModelScope.launch {
            val hist = withContext(Dispatchers.IO) {
                history.clear()
                history.load()
            }
            _state.value = _state.value.copy(history = hist)
        }
    }

    fun consumeMessage() { _state.value = _state.value.copy(message = null) }

    private fun querySize(uri: Uri): Long = runCatching {
        ctx.contentResolver.openAssetFileDescriptor(uri, "r")?.use { it.length } ?: -1L
    }.getOrDefault(-1L)

    private fun queryName(uri: Uri): String {
        var name = "image_${System.currentTimeMillis()}.jpg"
        runCatching {
            ctx.contentResolver.query(uri, null, null, null, null)?.use { c ->
                val idx = c.getColumnIndex(android.provider.OpenableColumns.DISPLAY_NAME)
                if (idx >= 0 && c.moveToFirst()) {
                    val v = c.getString(idx)
                    if (!v.isNullOrBlank()) name = v
                }
            }
        }
        return name
    }

    override fun onCleared() {
        ort.releaseAll()
        scanEngine.releaseMesmer()
        super.onCleared()
    }
}
