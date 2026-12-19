package com.kf7mxe.prescent.utils

import com.lightningkite.kiteui.FileReference
import com.lightningkite.kiteui.mimeType
import com.lightningkite.kiteui.views.AndroidAppContext
import java.io.File
import java.io.FileOutputStream
import java.util.UUID

actual suspend fun copyFileReferencesToPaths(fileRefs: List<FileReference>): List<String> {
    val context = AndroidAppContext.applicationCtx
    val cacheDir = File(context.cacheDir, "hdr_input").also { it.mkdirs() }
    val result = mutableListOf<String>()

    fileRefs.forEach { fileRef ->
        val uri = fileRef.uri
        val extension = when (fileRef.mimeType()) {
            "image/jpeg" -> "jpg"
            "image/png" -> "png"
            "image/webp" -> "webp"
            else -> "jpg"
        }
        val destFile = File(cacheDir, "${UUID.randomUUID()}.$extension")

        context.contentResolver.openInputStream(uri)?.use { input ->
            FileOutputStream(destFile).use { output ->
                input.copyTo(output)
            }
        }

        if (destFile.exists() && destFile.length() > 0) {
            result.add(destFile.absolutePath)
        }
    }

    return result
}

// Claude: bounded-storage sweep run at startup. Capture trees under filesDir are app data
// (the gallery reads them), so they get a long TTL; everything under cacheDir is disposable
// previews/imports and gets a short one.
fun cleanupOldFiles() {
    val context = AndroidAppContext.applicationCtx
    val now = System.currentTimeMillis()
    val thirtyDays = 30L * 24 * 60 * 60 * 1000
    val sevenDays = 7L * 24 * 60 * 60 * 1000

    for (name in listOf("captures", "brackets", "nightsight", "focusstack", "spatial", "quadbayer")) {
        File(context.filesDir, name).listFiles()?.forEach { entry ->
            if (now - entry.lastModified() > thirtyDays) entry.deleteRecursively()
        }
    }
    context.cacheDir.listFiles()?.forEach { entry ->
        if (now - entry.lastModified() > sevenDays) {
            if (entry.isDirectory) entry.deleteRecursively() else entry.delete()
        }
    }
}
