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
        if (opts.outWidth <= 0 || opts.outHeight <= 0) throw IllegalStateException("无法解析图片尺寸")
        var sample = 1
        while (max(opts.outWidth, opts.outHeight) / sample > maxSide) sample *= 2
        var bmp = BitmapFactory.decodeFile(file.absolutePath, BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }) ?: throw IllegalStateException("无法解码图片")
        // 文件路径同样要处理 EXIF 方向，否则 Mesmer 的裁剪窗口会落在错误位置
        val matrix = runCatching {
            when (ExifInterface(file.absolutePath).getAttributeInt(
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

    /**
     * Bitmap -> NCHW FloatArray。
     * capLongest > 0 时先把长边压到该值（NPR 专用）。
     */
    fun toTensor(src: Bitmap, spec: ModelSpec, capLongest: Int = 0): FloatArray {
        var bmp: Bitmap = src
        if (capLongest > 0 && max(src.width, src.height) > capLongest) {
            val s = capLongest.toFloat() / max(src.width, src.height)
            // cap 只发生在 NPR（动态尺寸），保持 Skia 双线性以贴近原始实现
            bmp = Bitmap.createScaledBitmap(
                src,
                max(16, (src.width * s).roundToInt()),
                max(16, (src.height * s).roundToInt()),
                true
            )
        }
        val size = spec.inputSize
        val isDynamic = spec.id == "npr"
        val w: Int; val h: Int

        // shortest_center_crop（PIL BICUBIC 同款核）与 stretch（双线性）都直接在
        // 像素数组上完成，避免中间 Bitmap 的创建与回收
        val px = IntArray(bmp.width * bmp.height)
        bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        if (bmp !== src && !bmp.isRecycled) bmp.recycle()   // cap 产生的中间位图，像素已拷出
        val pixels: IntArray
        when {
            isDynamic -> {
                w = bmp.width; h = bmp.height
                pixels = px
            }
            spec.resize == "shortest_center_crop" -> {
                // 官方预处理是 Pillow BICUBIC；Skia 双线性会带来 0.02~0.1 的分数偏移
                val s = size.toDouble() / min(bmp.width, bmp.height)
                val nw = max(size, (bmp.width * s).roundToInt())
                val nh = max(size, (bmp.height * s).roundToInt())
                val scaled = Resampler.resize(px, bmp.width, bmp.height, nw, nh, Resampler.Filter.BICUBIC)
                val x = (nw - size) / 2; val y = (nh - size) / 2
                val crop = IntArray(size * size)
                for (yy in 0 until size) System.arraycopy(scaled, (y + yy) * nw + x, crop, yy * size, size)
                pixels = crop; w = size; h = size
            }
            else -> {
                pixels = if (bmp.width != size || bmp.height != size) {
                    Resampler.resize(px, bmp.width, bmp.height, size, size, Resampler.Filter.BILINEAR)
                } else {
                    px
                }
                w = size; h = size
            }
        }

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
