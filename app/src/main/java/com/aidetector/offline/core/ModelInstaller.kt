package com.aidetector.offline.core

import android.content.Context
import java.io.File

/**
 * 模型文件状态维护。应用不再内置任何权重，模型要么由应用内下载，
 * 要么由用户从本地模型包导入到 filesDir/models。
 */
object ModelInstaller {

    fun isInstalled(ctx: Context, spec: ModelSpec): Boolean {
        val f = File(ModelRegistry.modelsDir(ctx), spec.file)
        return f.exists() && f.length() > 1024
    }

    fun delete(ctx: Context, spec: ModelSpec): Boolean {
        val dir = ModelRegistry.modelsDir(ctx)
        File(dir, spec.file + ".part").delete()
        val f = File(dir, spec.file)
        return f.exists() && f.delete()
    }
}
