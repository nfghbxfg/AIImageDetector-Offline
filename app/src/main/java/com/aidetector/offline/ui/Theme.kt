package com.aidetector.offline.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

val Bg = Color(0xFF0B1220)
val CardBg = Color(0xFF111A2E)
val CardBg2 = Color(0xFF16213A)
val Accent = Color(0xFF38BDF8)
val TextMain = Color(0xFFE2E8F0)
val TextDim = Color(0xFF94A3B8)
val Ok = Color(0xFF34D399)
val Warn = Color(0xFFFBBF24)
val Bad = Color(0xFFF87171)

@Composable
fun SectionCard(modifier: Modifier = Modifier, content: @Composable ColumnScope.() -> Unit) {
    Column(
        modifier
            .fillMaxWidth()
            .background(CardBg, RoundedCornerShape(16.dp))
            .padding(16.dp),
        content = content
    )
}

@Composable
fun TierChip(text: String, color: Color) {
    Box(
        Modifier
            .background(color.copy(alpha = 0.15f), RoundedCornerShape(999.dp))
            .padding(horizontal = 10.dp, vertical = 4.dp)
    ) {
        Text(text, color = color, fontSize = 12.sp, fontWeight = FontWeight.Medium)
    }
}

@Composable
fun LabelText(text: String, color: Color = TextDim) {
    Text(text, color = color, fontSize = 12.sp)
}

@Composable
fun BodyText(text: String, color: Color = TextMain, size: Int = 14) {
    Text(text, color = color, fontSize = size.sp, lineHeight = (size + 5).sp)
}

@Composable
fun PrimaryButton(text: String, enabled: Boolean = true, onClick: () -> Unit) {
    Button(
        onClick = onClick,
        enabled = enabled,
        modifier = Modifier.fillMaxWidth().height(48.dp),
        colors = ButtonDefaults.buttonColors(
            containerColor = Accent,
            contentColor = Color(0xFF04121F),
            disabledContainerColor = Color(0xFF1E293B),
            disabledContentColor = TextDim
        ),
        shape = RoundedCornerShape(12.dp)
    ) { Text(text, fontWeight = FontWeight.SemiBold) }
}

@Composable
fun EmptyHint(text: String) {
    Box(Modifier.fillMaxWidth().padding(vertical = 40.dp), contentAlignment = Alignment.Center) {
        Text(text, color = TextDim, fontSize = 13.sp)
    }
}
