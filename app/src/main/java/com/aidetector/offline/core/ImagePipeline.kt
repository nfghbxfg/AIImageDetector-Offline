package com.aidetector.offline.core

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import java.io.File
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

object ImagePipeline {

    /** 解码并应用 EXIF 方向，长边不超过 maxSide，避免 OOM */
    fun load(ctx: Context, uri: Uri, maxSide: Int = 2560): Bitmap {
        val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        // 注意：inJustDecodeBounds 时 decodeStream 必定返回 null，不能拿返回值判断流是否可用
        val probe = ctx.contentResolver.openInputStream(uri)
            ?: throw IllegalStateException("无法读取图片")
        probe.use { BitmapFactory.decodeStream(it, null, opts) }
        if (opts.outWidth <= 0 || opts.outHeight <= 0) throw IllegalStateException("无法解析图片尺寸")
        var sample = 1
        while (max(opts.outWidth, opts.outHeight) / sample > maxSide) sample *= 2
        val decodeOpts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        var bmp = ctx.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, decodeOpts)
        } ?: throw IllegalStateException("无法解码图片")

        // EXIF 方向：同时处理旋转与镜像，前置摄像头照片常见
        val matrix = runCatching {
            ctx.contentResolver.openInputStream(uri)?.use { ins ->
                when (ExifInterface(ins).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL
                )) {
                    ExifInterface.ORIENTATION_ROTATE_90 -> Matrix().apply { postRotate(90f) }
                    ExifInterface.ORIENTATION_ROTATE_180 -> Matrix().apply { postRotate(180f) }
                    ExifInterface.ORIENTATION_ROTATE_270 -> Matrix().apply { postRotate(270f) }
                    ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> Matrix().apply { postScale(-1f, 1f) }
                    ExifInterface.ORIENTATION_FLIP_VERTICAL -> Matrix().apply { postScale(1f, -1f) }
                    ExifInterface.ORIENTATION_TRANSPOSE -> Matrix().apply { postRotate(90f); postScale(-1f, 1f) }
                    ExifInterface.ORIENTATION_TRANSVERSE -> Matrix().apply { postRotate(270f); postScale(-1f, 1f) }
                    else -> null
                }
            }
        }.getOrNull()

        if (matrix != null) {
            val rotated = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, matrix, true)
            if (rotated !== bmp) {
                bmp.recycle()
                bmp = rotated
            }
        }
        return bmp
    }

    fun load(file: File, maxSide: Int = 2560): Bitmap {
        val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, opts)
        var sample = 1
        while (max(opts.outWidth, opts.outHeight) / sample > maxSide) sample *= 2
        return BitmapFactory.decodeFile(file.absolutePath, BitmapFactory.Options().apply { inSampleSize = sample })
            ?: throw IllegalStateException("无法解码图片")
    }

    /**
     * Bitmap -> NCHW FloatArray。
     * capLongest > 0 时先把长边压到该值（NPR 专用）。
     */
    fun toTensor(src: Bitmap, spec: ModelSpec, capLongest: Int = 0): FloatArray {
        var bmp: Bitmap = src
        var owned: Bitmap? = null   // 由本函数创建、需要回收的中间位图

        fun swap(newBmp: Bitmap) {
            if (owned != null && owned !== newBmp && owned !== src) owned!!.recycle()
            owned = if (newBmp !== src) newBmp else null
            bmp = newBmp
        }

        if (capLongest > 0 && max(src.width, src.height) > capLongest) {
            val s = capLongest.toFloat() / max(src.width, src.height)
            swap(
                Bitmap.createScaledBitmap(
                    src,
                    max(16, (src.width * s).roundToInt()),
                    max(16, (src.height * s).roundToInt()),
                    true
                )
            )
        }
        val size = spec.inputSize
        val isDynamic = spec.id == "npr"
        val w: Int; val h: Int
        when {
            isDynamic -> {
                w = bmp.width; h = bmp.height
            }
            spec.resize == "shortest_center_crop" -> {
                val s = size.toFloat() / min(bmp.width, bmp.height)
                val nw = max(size, (bmp.width * s).roundToInt())
                val nh = max(size, (bmp.height * s).roundToInt())
                val scaled = Bitmap.createScaledBitmap(bmp, nw, nh, true)
                val x = (nw - size) / 2; val y = (nh - size) / 2
                val crop = Bitmap.createBitmap(scaled, x, y, size, size)
                if (scaled !== crop && scaled !== bmp) scaled.recycle()
                swap(crop)
                w = size; h = size
            }
            else -> {
                if (bmp.width != size || bmp.height != size) {
                    swap(Bitmap.createScaledBitmap(bmp, size, size, true))
                }
                w = size; h = size
            }
        }

        val pixels = IntArray(w * h)
        bmp.getPixels(pixels, 0, w, 0, 0, w, h)
        val out = FloatArray(3 * w * h)
        val plane = w * h
        val mean = spec.mean
        val std = spec.std
        for (i in pixels.indices) {
            val p = pixels[i]
            val r = ((p shr 16) and 0xFF) / 255f
            val g = ((p shr 8) and 0xFF) / 255f
            val b = (p and 0xFF) / 255f
            out[i] = (r - mean[0]) / std[0]
            out[plane + i] = (g - mean[1]) / std[1]
            out[2 * plane + i] = (b - mean[2]) / std[2]
        }
        if (owned != null && owned !== src) owned!!.recycle()
        return out
    }

    fun dimsOf(src: Bitmap, spec: ModelSpec, capLongest: Int = 0): Pair<Int, Int> {
        if (spec.id == "npr") {
            var w = src.width; var h = src.height
            if (capLongest > 0 && max(w, h) > capLongest) {
                val s = capLongest.toFloat() / max(w, h)
                w = max(16, (w * s).roundToInt()); h = max(16, (h * s).roundToInt())
            }
            return w to h
        }
        return spec.inputSize to spec.inputSize
    }
}
