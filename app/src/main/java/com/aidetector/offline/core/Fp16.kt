package com.aidetector.offline.core

import kotlin.math.abs

/**
 * fp32 -> fp16（舍入到最近偶数）再回到 fp32 的位级实现。
 * 官方 Mesmer 头在推理前把特征按 fp16 精度舍入，这里必须逐位一致。
 */
object Fp16 {

    /** 官方 FP16_MAX：clip 到 ±65000 后再 half()（65000 舍入到 64992，而不是 65504） */
    const val CLAMP = 65000f

    fun round(v0: Float): Float {
        if (v0.isNaN()) return 0f
        val v = v0.coerceIn(-CLAMP, CLAMP)
        if (v >= 65504f || v <= -65504f) return v
        val bits = java.lang.Float.floatToRawIntBits(v)
        val sign = (bits ushr 16) and 0x8000
        var e = ((bits ushr 23) and 0xFF) - 127 + 15
        val mant = bits and 0x7FFFFF
        val hb: Int
        if (e <= 0) {
            if (e < -10) {
                hb = sign
            } else {
                // 次正规：补上隐含位后右移，四舍五入到偶数
                val m = mant or 0x800000
                val shift = 14 - e
                val half = 1 shl (shift - 1)
                val r = m and ((1 shl shift) - 1)
                var q = m ushr shift
                if (r > half || (r == half && (q and 1) == 1)) q += 1
                hb = sign or q
            }
        } else if (e >= 31) {
            hb = sign or 0x7C00
        } else {
            val m = mant ushr 13
            val r = mant and 0x1FFF
            var rounded = m
            if (r > 0x1000 || (r == 0x1000 && (m and 1) == 1)) rounded = m + 1
            if (rounded == 0x400) { e += 1; rounded = 0 }
            hb = if (e >= 31) sign or 0x7C00 else sign or (e shl 10) or rounded
        }
        // fp16 位 -> fp32 位
        val hs = (hb and 0x8000) shl 16
        val he = (hb shr 10) and 0x1F
        val hm = hb and 0x3FF
        val fb = when {
            he == 0 -> if (hm == 0) hs else {
                var m = hm; var ex = -1
                while (m and 0x400 == 0) { m = m shl 1; ex-- }
                hs or ((ex + 127) shl 23) or ((m and 0x3FF) shl 13)
            }
            he == 31 -> hs or 0x7F800000 or (hm shl 13)
            else -> hs or ((he - 15 + 127) shl 23) or (hm shl 13)
        }
        return java.lang.Float.intBitsToFloat(fb)
    }

    /** 供数值验证：与给定半精度位模式（0..65535）对应的 fp32 值 */
    fun fromHalfBits(hb: Int): Float {
        val hs = (hb and 0x8000) shl 16
        val he = (hb shr 10) and 0x1F
        val hm = hb and 0x3FF
        val fb = when {
            he == 0 -> if (hm == 0) hs else {
                var m = hm; var ex = -1
                while (m and 0x400 == 0) { m = m shl 1; ex-- }
                hs or ((ex + 127) shl 23) or ((m and 0x3FF) shl 13)
            }
            he == 31 -> hs or 0x7F800000 or (hm shl 13)
            else -> hs or ((he - 15 + 127) shl 23) or (hm shl 13)
        }
        return java.lang.Float.intBitsToFloat(fb)
    }

    fun toHalfBits(v: Float): Int {
        val r = round(v)
        if (r.isNaN()) return 0x7E00
        val bits = java.lang.Float.floatToRawIntBits(r)
        val sign = (bits ushr 16) and 0x8000
        val e = ((bits ushr 23) and 0xFF) - 127 + 15
        val mant = bits and 0x7FFFFF
        return when {
            e <= 0 -> sign or ((mant or 0x800000) ushr (14 - e).coerceAtMost(23))
            else -> sign or (e shl 10) or (mant ushr 13)
        }
    }

    fun sameSignMagnitude(a: Float, b: Float): Boolean = (a == b) || (abs(a) == abs(b))
}
