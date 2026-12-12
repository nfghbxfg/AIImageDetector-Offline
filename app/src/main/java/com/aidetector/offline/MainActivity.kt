package com.aidetector.offline

import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.aidetector.offline.core.*
import com.aidetector.offline.data.HistoryEntry
import com.aidetector.offline.ui.*

class MainActivity : ComponentActivity() {

    private val vm: MainViewModel by viewModels()

    override fun onCreate(savedInstanceState: android.os.Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme(primary = Accent, background = Bg, surface = CardBg)) {
                val st by vm.state.collectAsStateWithLifecycle()
                Surface(Modifier.fillMaxSize(), color = Bg) {
                    AppRoot(vm, st)
                }
            }
        }
        handleIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIntent(intent)
    }

    /** 处理"分享图片到本应用"，此前清单声明了 SEND 但代码从未读取 */
    private fun handleIntent(i: Intent?) {
        if (i?.action != Intent.ACTION_SEND) return
        val uri: Uri? = if (Build.VERSION.SDK_INT >= 33) {
            i.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
        } else {
            @Suppress("DEPRECATION")
            i.getParcelableExtra(Intent.EXTRA_STREAM)
        }
        if (uri != null) {
            vm.setTab(0)
            vm.pickImage(uri)
        }
    }
}

@Composable
fun AppRoot(vm: MainViewModel, st: UiState) {
    val snackbar = remember { SnackbarHostState() }
    LaunchedEffect(st.message) {
        st.message?.let { snackbar.showSnackbar(it); vm.consumeMessage() }
    }
    Scaffold(
        snackbarHost = { SnackbarHost(snackbar) },
        containerColor = Bg
    ) { pad ->
        Box(Modifier.padding(pad)) {
            if (st.preparing) PrepareScreen(st) else MainScaffold(vm, st)
        }
    }
}

@Composable
fun PrepareScreen(st: UiState) {
    Column(
        Modifier.fillMaxSize().padding(32.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text("AI 图像检测", fontSize = 24.sp, color = TextMain, fontWeight = FontWeight.Bold)
        Spacer(Modifier.height(8.dp))
        Text(st.prepareLabel, color = TextDim, fontSize = 13.sp)
        Spacer(Modifier.height(20.dp))
        LinearProgressIndicator(
            progress = { st.prepareProgress },
            modifier = Modifier.fillMaxWidth().height(8.dp).clip(RoundedCornerShape(4.dp)),
            color = Accent,
            trackColor = CardBg2
        )
        Spacer(Modifier.height(12.dp))
        Text("${(st.prepareProgress * 100).toInt()}%（正在加载模型清单）",
            color = TextDim, fontSize = 12.sp)
    }
}

@Composable
fun MainScaffold(vm: MainViewModel, st: UiState) {
    Scaffold(
        containerColor = Bg,
        bottomBar = {
            NavigationBar(containerColor = CardBg, tonalElevation = 0.dp) {
                val tabs = listOf(
                    "检测" to Icons.Filled.Search,
                    "对比" to Icons.Filled.CompareArrows,
                    "历史" to Icons.Filled.History,
                    "模型" to Icons.Filled.Memory
                )
                tabs.forEachIndexed { i, (label, icon) ->
                    NavigationBarItem(
                        selected = st.tab == i,
                        onClick = { vm.setTab(i) },
                        icon = { Icon(icon, label) },
                        label = { Text(label, fontSize = 11.sp) },
                        colors = NavigationBarItemDefaults.colors(
                            selectedIconColor = Accent, selectedTextColor = Accent,
                            unselectedIconColor = TextDim, unselectedTextColor = TextDim,
                            indicatorColor = Accent.copy(alpha = 0.12f)
                        )
                    )
                }
            }
        }
    ) { pad ->
        Box(Modifier.padding(pad).fillMaxSize()) {
            when (st.tab) {
                0 -> ScanTab(vm, st)
                1 -> CompareTab(vm, st)
                2 -> HistoryTab(vm, st)
                else -> ModelsTab(vm, st)
            }
        }
    }
}

/* ---------------- 检测 ---------------- */

@Composable
fun ScanTab(vm: MainViewModel, st: UiState) {
    val pick = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        uri?.let { vm.pickImage(it) }
    }
    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        if (st.models.isNotEmpty() && st.readyIds.isEmpty()) {
            SectionCard {
                Text("尚未安装模型", color = Warn, fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
                Spacer(Modifier.height(6.dp))
                Text("APK 不内置权重。请到「模型」页下载公开模型，或导入自行转换的模型包。", color = TextDim, fontSize = 12.sp)
                Spacer(Modifier.height(10.dp))
                PrimaryButton("去模型页") { vm.setTab(3) }
            }
        }
        ImagePickCard(st, onPick = {
            pick.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        })

        SectionCard {
            LabelText("检测模式")
            Spacer(Modifier.height(10.dp))
            FlowChips(
                // 对比/自定义需要在「对比」页勾选模型，放到这里会必然报"没有可用模型"
                options = ScanMode.entries.filter { it != ScanMode.COMPARE && it != ScanMode.CUSTOM },
                selected = st.mode,
                label = { it.cn },
                onSelect = { if (!st.scanning) vm.setMode(it) }
            )
            Spacer(Modifier.height(8.dp))
            Text(st.mode.desc, color = TextDim, fontSize = 11.sp)
        }

        PrimaryButton(
            text = if (st.scanning) st.scanStep.ifBlank { "检测中…" } else "开始检测",
            enabled = !st.scanning && st.image != null
        ) { vm.scan() }

        st.result?.let { ResultCard(it) }
    }
}

@Composable
fun ImagePickCard(st: UiState, onPick: () -> Unit) {
    Box(
        Modifier
            .fillMaxWidth()
            .height(if (st.image == null) 170.dp else 240.dp)
            .clip(RoundedCornerShape(16.dp))
            .background(CardBg)
            .clickable { onPick() }
    ) {
        if (st.image != null) {
            val boxes = st.result?.boxes.orEmpty()
            Image(
                st.image.asImageBitmap(), null,
                modifier = Modifier
                    .fillMaxSize()
                    .drawWithContent {
                        drawContent()
                        val bmp = st.image ?: return@drawWithContent
                        // ContentScale.Fit 的缩放与居中偏移
                        val scale = minOf(size.width / bmp.width, size.height / bmp.height)
                        val ox = (size.width - bmp.width * scale) / 2f
                        val oy = (size.height - bmp.height * scale) / 2f
                        boxes.forEach { box ->
                            val color = if (box.isTrufor) Color(0xFF22D3EE) else Color(0xFFFF3B30)
                            drawRect(
                                color = color,
                                topLeft = androidx.compose.ui.geometry.Offset(
                                    ox + box.rect.left * scale,
                                    oy + box.rect.top * scale
                                ),
                                size = androidx.compose.ui.geometry.Size(
                                    (box.rect.width()).coerceAtLeast(1) * scale,
                                    (box.rect.height()).coerceAtLeast(1) * scale
                                ),
                                style = Stroke(width = 3.dp.toPx())
                            )
                        }
                    },
                contentScale = ContentScale.Fit
            )
            Box(
                Modifier.align(Alignment.BottomEnd).padding(10.dp)
                    .background(Color(0xAA0B1220), RoundedCornerShape(8.dp))
                    .padding(horizontal = 8.dp, vertical = 4.dp)
            ) { Text("点击更换", color = TextDim, fontSize = 11.sp) }
            if (st.result?.boxesPending == true) {
                Box(
                    Modifier.align(Alignment.TopStart).padding(8.dp)
                        .background(Color(0xAA0B1220), RoundedCornerShape(6.dp))
                        .padding(horizontal = 8.dp, vertical = 4.dp)
                ) { Text("热点分析中…", color = Accent, fontSize = 10.sp) }
            }
        } else {
            Column(
                Modifier.align(Alignment.Center),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Icon(Icons.Filled.AddPhotoAlternate, null, tint = Accent, modifier = Modifier.size(36.dp))
                Spacer(Modifier.height(8.dp))
                Text("选择图片", color = TextMain, fontSize = 15.sp)
                Text("支持 JPG / PNG / WebP，全程本地处理", color = TextDim, fontSize = 11.sp)
            }
        }
    }
}

@Composable
fun <T> FlowChips(options: List<T>, selected: T, label: (T) -> String, onSelect: (T) -> Unit) {
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        options.chunked(3).forEach { row ->
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                row.forEach { opt ->
                    val sel = opt == selected
                    Box(
                        Modifier
                            .weight(1f)
                            .clip(RoundedCornerShape(10.dp))
                            .background(if (sel) Accent.copy(alpha = 0.18f) else CardBg2)
                            .clickable { onSelect(opt) }
                            .padding(vertical = 9.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            label(opt),
                            color = if (sel) Accent else TextDim,
                            fontSize = 12.sp,
                            fontWeight = if (sel) FontWeight.SemiBold else FontWeight.Normal
                        )
                    }
                }
                // 补齐最后一行，保持三列等宽
                repeat(3 - row.size) { Spacer(Modifier.weight(1f)) }
            }
        }
    }
}

@Composable
fun ResultCard(r: ScanResult) {
    val color = when (r.decision.verdict) {
        Verdict.AI -> Bad
        Verdict.NOT_FOUND -> Ok
        else -> Warn
    }
    SectionCard {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(r.decision.verdict.cn, fontSize = 20.sp, color = color, fontWeight = FontWeight.Bold)
            Spacer(Modifier.width(10.dp))
            TierChip("置信度 ${r.decision.tier.cn}", color)
            Spacer(Modifier.weight(1f))
            Text("${r.totalMs} ms", color = TextDim, fontSize = 11.sp)
        }
        Spacer(Modifier.height(6.dp))
        val labelText = when (r.decision.label) {
            SubLabel.NONE -> "分类：未发现 AI 痕迹"
            SubLabel.UNKNOWN -> "分类：类型未定（可用「精细分析」定位后再判）"
            else -> "分类：${r.decision.label.cn}"
        }
        Text(labelText, color = if (r.decision.label == SubLabel.UNKNOWN) TextDim else TextMain, fontSize = 13.sp)
        Spacer(Modifier.height(6.dp))
        Text(r.decision.headlineDetail, color = TextDim, fontSize = 12.sp)
        Spacer(Modifier.height(14.dp))
        HorizontalDivider(color = Color(0xFF1E293B))
        Spacer(Modifier.height(10.dp))
        Text("检测依据", color = TextMain, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
        Spacer(Modifier.height(8.dp))
        r.decision.evidence.forEach { e ->
            Row(Modifier.padding(vertical = 3.dp)) {
                Text(
                    if (e.positive) "✓" else "·",
                    color = if (e.positive) Ok else TextDim,
                    fontSize = 13.sp,
                    modifier = Modifier.width(18.dp)
                )
                Column {
                    Text(e.title, color = TextMain, fontSize = 12.sp, fontWeight = FontWeight.Medium)
                    Text(e.detail, color = TextDim, fontSize = 11.sp, lineHeight = 15.sp)
                }
            }
        }
        if (r.boxes.isNotEmpty()) {
            Spacer(Modifier.height(10.dp))
            Text(
                if (r.boxes.any { it.isTrufor }) "青色框 = 疑似篡改区域（TruFor）"
                else "红框 = 疑似 AI 区域（Mesmer，实验性）",
                color = if (r.boxes.any { it.isTrufor }) Color(0xFF22D3EE) else Color(0xFFFF3B30),
                fontSize = 11.sp
            )
        }
        if (r.forensics.isNotEmpty()) {
            Spacer(Modifier.height(12.dp))
            Text("取证特征（只作解释，不参与判定）", color = TextMain, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.height(6.dp))
            r.forensics.forEach { e ->
                Row(Modifier.padding(vertical = 2.dp)) {
                    Text(if (e.positive) "!" else "·", color = if (e.positive) Warn else TextDim,
                        fontSize = 12.sp, modifier = Modifier.width(16.dp))
                    Text("${e.title}：${e.detail}", color = TextDim, fontSize = 11.sp)
                }
            }
        }
        if (r.warnings.isNotEmpty()) {
            Spacer(Modifier.height(10.dp))
            Text("注意：" + r.warnings.joinToString("；"), color = Warn, fontSize = 11.sp)
        }
        Spacer(Modifier.height(12.dp))
        Text("各模型打分", color = TextMain, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
        Spacer(Modifier.height(6.dp))
        r.outputs.sortedByDescending { if (it.ok) it.aiProb else -1f }.forEach { o ->
            Row(Modifier.fillMaxWidth().padding(vertical = 2.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(
                    o.modelId + if (o.flipped) "（已翻转）" else "",
                    color = TextDim, fontSize = 11.sp, modifier = Modifier.weight(1f)
                )
                if (o.ok) {
                    Text(String.format("%.2f", o.aiProb), color = TextMain, fontSize = 11.sp, modifier = Modifier.width(44.dp))
                } else {
                    Text("失败", color = Warn, fontSize = 11.sp, modifier = Modifier.width(44.dp))
                }
                Text("${o.ms}ms", color = TextDim, fontSize = 10.sp, modifier = Modifier.width(52.dp))
            }
        }
    }
}

/* ---------------- 对比 ---------------- */

@Composable
fun CompareTab(vm: MainViewModel, st: UiState) {
    val pick = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        uri?.let { vm.pickImage(it) }
    }
    Column(Modifier.fillMaxSize().padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        if (st.image == null) {
            ImagePickCard(st) {
                pick.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
            }
        } else {
            Box(
                Modifier.fillMaxWidth().height(120.dp).clip(RoundedCornerShape(12.dp)).background(CardBg)
                    .clickable { pick.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }
            ) {
                Image(st.image.asImageBitmap(), null, Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
            }
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("选择模型（${st.compareSelected.size}）", color = TextMain, fontSize = 13.sp)
            Spacer(Modifier.weight(1f))
            Text("已就绪 ${st.readyIds.size}/${st.models.size}", color = TextDim, fontSize = 11.sp)
        }
        LazyColumn(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            items(st.models) { m ->
                val ready = m.id in st.readyIds
                val sel = m.id in st.compareSelected
                Row(
                    Modifier.fillMaxWidth()
                        .clip(RoundedCornerShape(10.dp))
                        .background(if (sel) Accent.copy(alpha = 0.12f) else CardBg)
                        .clickable(enabled = ready) { vm.toggleCompare(m.id) }
                        .padding(horizontal = 12.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Checkbox(checked = sel, onCheckedChange = { vm.toggleCompare(m.id) }, enabled = ready)
                    Column(Modifier.weight(1f)) {
                        Text(m.name, color = if (ready) TextMain else TextDim, fontSize = 12.sp)
                        Text(
                            if (ready) "AUC ${m.auc} · ${m.license.ifBlank { "未声明" }}"
                            else "未安装",
                            color = TextDim, fontSize = 10.sp
                        )
                    }
                }
            }
        }
        PrimaryButton(
            if (st.scanning) st.scanStep.ifBlank { "运行中…" } else "运行对比",
            enabled = !st.scanning && st.image != null && st.compareSelected.isNotEmpty()
        ) { vm.runCompare() }
        if (st.compareResults.isNotEmpty()) {
            Text("结果", color = TextMain, fontSize = 13.sp)
            LazyColumn(Modifier.height(180.dp)) {
                items(st.compareResults.sortedByDescending { it.aiProb }) { o ->
                    Row(Modifier.fillMaxWidth().padding(vertical = 2.dp)) {
                        Text(
                    o.modelId + if (o.flipped) "（已翻转）" else "",
                    color = TextDim, fontSize = 11.sp, modifier = Modifier.weight(1f)
                )
                        if (o.ok) {
                            Text(String.format("%.3f", o.aiProb), color = TextMain, fontSize = 11.sp)
                        } else {
                            Text("失败", color = Warn, fontSize = 11.sp)
                        }
                        Spacer(Modifier.width(12.dp))
                        Text("${o.ms}ms", color = TextDim, fontSize = 10.sp)
                    }
                }
            }
        }
    }
}

/* ---------------- 历史 ---------------- */

@Composable
fun HistoryTab(vm: MainViewModel, st: UiState) {
    Column(Modifier.fillMaxSize().padding(16.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("历史记录（${st.history.size}）", color = TextMain, fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.weight(1f))
            if (st.history.isNotEmpty()) {
                Text("清空", color = Bad, fontSize = 12.sp, modifier = Modifier.clickable { vm.clearHistory() })
            }
        }
        Spacer(Modifier.height(10.dp))
        if (st.history.isEmpty()) {
            EmptyHint("还没有检测记录")
        } else {
            LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                items(st.history, key = { it.id }) { h -> HistoryRow(h, onDelete = { vm.deleteHistory(h.id) }) }
            }
        }
    }
}

@Composable
fun HistoryRow(h: HistoryEntry, onDelete: () -> Unit) {
    val color = when (h.verdict) {
        "AI 生成" -> Bad
        "未发现 AI 痕迹" -> Ok
        else -> Warn
    }
    Row(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(CardBg)
            .padding(12.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Column(Modifier.weight(1f)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(h.verdict, color = color, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
                Spacer(Modifier.width(6.dp))
                Text(h.tier, color = TextDim, fontSize = 10.sp)
            }
            Spacer(Modifier.height(3.dp))
            Text("${h.mode} · ${h.fileName}", color = TextDim, fontSize = 11.sp, maxLines = 1)
            Text(h.timeText(), color = TextDim, fontSize = 10.sp)
        }
        IconButton(onClick = onDelete) {
            Icon(Icons.Filled.Delete, null, tint = TextDim, modifier = Modifier.size(18.dp))
        }
    }
}

/* ---------------- 模型 ---------------- */

@Composable
fun ModelsTab(vm: MainViewModel, st: UiState) {
    val importLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        uri?.let { vm.importModel(it) }
    }
    var pendingDelete by remember { mutableStateOf<ModelSpec?>(null) }
    val readyCount = st.readyIds.size
    Column(Modifier.fillMaxSize().padding(16.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("模型管理", color = TextMain, fontSize = 16.sp, fontWeight = FontWeight.Bold)
            Spacer(Modifier.weight(1f))
            Text("已就绪 $readyCount/${st.models.size}", color = if (readyCount == 0) Warn else TextDim, fontSize = 12.sp)
        }
        Spacer(Modifier.height(4.dp))
        Text("APK 不内置权重：全部模型均可在应用内下载（公开 ONNX 走 HF 镜像站，自制 ONNX 走 GitHub 模型资产）。", color = TextDim, fontSize = 11.sp)
        Spacer(Modifier.height(4.dp))
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("共 ${st.models.count { it.canDownload }} 个可直接下载 · ${st.models.count { it.needImport }} 个需导入",
                color = TextDim, fontSize = 11.sp)
            Spacer(Modifier.weight(1f))
            Text("导入文件", color = Accent, fontSize = 12.sp,
                modifier = Modifier.clickable(enabled = !st.importing) { importLauncher.launch(arrayOf("*/*")) })
        }
        if (st.importing) {
            Spacer(Modifier.height(6.dp))
            LinearProgressIndicator(
                modifier = Modifier.fillMaxWidth().height(3.dp).clip(RoundedCornerShape(2.dp)),
                color = Accent, trackColor = CardBg2
            )
            Spacer(Modifier.height(2.dp))
            Text("正在导入，请勿退出…", color = Accent, fontSize = 10.sp)
        }
        Spacer(Modifier.height(10.dp))
        LazyColumn(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            items(st.models, key = { it.id }) { m ->
                val ready = m.id in st.readyIds
                val prog = st.downloads[m.id]
                Row(
                    Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(CardBg)
                        .padding(horizontal = 12.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Box(
                        Modifier.size(8.dp).background(
                            when {
                                ready -> Ok
                                prog != null -> Accent
                                else -> Color(0xFF334155)
                            }, RoundedCornerShape(4.dp)
                        )
                    )
                    Spacer(Modifier.width(10.dp))
                    Column(Modifier.weight(1f)) {
                        Text(m.name, color = TextMain, fontSize = 12.sp, maxLines = 1)
                        Text(
                            "${"%.0f".format(m.bytes / 1048576f)} MB · ${m.role} · AUC ${m.auc}" +
                                    when {
                                        m.flip -> " · 反向（已翻转）"
                                        !m.vote -> " · 不参与投票"
                                        else -> ""
                                    },
                            color = TextDim, fontSize = 10.sp
                        )
                        Spacer(Modifier.height(3.dp))
                        when {
                            m.isRetired -> Text("已停用 · 可删除（删除后不再显示）", color = Warn, fontSize = 10.sp)
                            prog != null -> {
                                LinearProgressIndicator(
                                    progress = { prog },
                                    modifier = Modifier.fillMaxWidth().height(4.dp).clip(RoundedCornerShape(2.dp)),
                                    color = Accent,
                                    trackColor = CardBg2
                                )
                                Spacer(Modifier.height(2.dp))
                                Text("下载中 ${(prog * 100).toInt()}%（可中断续传）", color = Accent, fontSize = 10.sp)
                            }
                            m.isComposite -> Text(
                                if (ready) "已就绪 · 6 组件齐全" else "需下载 6 个 Mesmer 组件",
                                color = if (ready) Ok else Warn, fontSize = 10.sp
                            )
                            ready -> Text("已就绪", color = Ok, fontSize = 10.sp)
                            m.canDownload -> Text(
                                when {
                                    m.url.contains("github.com") -> "可下载 · GitHub 模型资产"
                                    m.urlHf.isNotBlank() -> "可下载 · HF 镜像（主站备用）"
                                    else -> "可下载 · HF 镜像站"
                                },
                                color = TextDim, fontSize = 10.sp
                            )
                            m.needImport -> Text("需导入独立模型包", color = Warn, fontSize = 10.sp)
                            else -> Text("无可用 ONNX 源", color = TextDim, fontSize = 10.sp)
                        }
                    }
                    Spacer(Modifier.width(6.dp))
                    when {
                        prog != null -> IconButton(onClick = { vm.cancelDownload(m.id) }) {
                            Icon(Icons.Filled.Close, "暂停", tint = TextDim, modifier = Modifier.size(16.dp))
                        }
                        m.isRetired -> IconButton(onClick = { pendingDelete = m }) {
                            Icon(Icons.Filled.Delete, null, tint = Warn, modifier = Modifier.size(16.dp))
                        }
                        m.isComposite -> Text("组件", color = TextDim, fontSize = 11.sp, modifier = Modifier.padding(6.dp))
                        ready -> IconButton(onClick = { pendingDelete = m }) {
                            Icon(Icons.Filled.Delete, null, tint = TextDim, modifier = Modifier.size(16.dp))
                        }
                        m.canDownload -> Text(
                            "下载", color = Accent, fontSize = 12.sp,
                            modifier = Modifier.clickable { vm.downloadModel(m.id) }.padding(6.dp)
                        )
                        m.needImport -> Text(
                            "导入", color = Accent, fontSize = 12.sp,
                            modifier = Modifier.clickable { importLauncher.launch(arrayOf("*/*")) }.padding(6.dp)
                        )
                        else -> Text("—", color = TextDim, fontSize = 12.sp, modifier = Modifier.padding(6.dp))
                    }
                }
            }
        }
    }
    pendingDelete?.let { spec ->
        AlertDialog(
            onDismissRequest = { pendingDelete = null },
            title = { Text("删除模型") },
            text = {
                Text(
                    if (spec.isRetired)
                        "确定删除 ${spec.name}？\n该模型已被 Mesmer 替代，删除后将不再显示。"
                    else
                        "确定删除 ${spec.name}（${"%.0f".format(spec.bytes / 1048576f)} MB）？\n" +
                                "删除后需要重新下载或导入才能使用。"
                )
            },
            confirmButton = {
                TextButton(onClick = {
                    vm.deleteModel(spec.id)
                    pendingDelete = null
                }) { Text("删除", color = Bad) }
            },
            dismissButton = {
                TextButton(onClick = { pendingDelete = null }) { Text("取消", color = TextDim) }
            },
            containerColor = CardBg,
            titleContentColor = TextMain,
            textContentColor = TextDim,
        )
    }
}
