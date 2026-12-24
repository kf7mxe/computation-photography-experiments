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
/** The app's own folders of raw captures, with a name for the Storage page; stitched spheres are kept separately. */
private val captureFolders = listOf(
    "brackets" to "HDR sets",
    "nightsight" to "Night sets",
    "focusstack" to "Focus sweeps",
    "spatial" to "Two-lens pairs",
    "quadbayer" to "Full-res RAW",
    "captures" to "Photo sphere frames",
    "sphere3d" to "3D sphere spins",
    "timelapse" to "Timelapse frames",
    "extra" to "Long Exp, Scan and Magnify",
    "photo" to "Photos waiting to process",
)

/** Deletes raw capture sets older than the Storage setting allows, except ones marked to keep, and old temporary files. */
fun cleanupOldFiles() {
    val context = AndroidAppContext.applicationCtx
    val now = System.currentTimeMillis()
    val days = com.kf7mxe.prescent.retentionDaysStore.value.toLongOrNull() ?: 30
    val sevenDays = 7L * 24 * 60 * 60 * 1000

    if (days > 0) for ((name, _) in captureFolders) {
        File(context.filesDir, name).listFiles()?.forEach { entry ->
            val kept = File(entry, KEEP_MARKER).exists()
            if (!kept && now - entry.lastModified() > days * 24 * 60 * 60 * 1000) entry.deleteRecursively()
        }
    }
    context.cacheDir.listFiles()?.forEach { entry ->
        if (now - entry.lastModified() > sevenDays) {
            if (entry.isDirectory) entry.deleteRecursively() else entry.delete()
        }
    }
}

actual fun storageUse(): List<StorageUse> {
    val context = AndroidAppContext.applicationCtx
    val folders = captureFolders.map { (name, label) -> Triple(name, label, File(context.filesDir, name)) } +
        Triple("spheres", "Stitched spheres (copies are in your gallery)", File(context.filesDir, "spheres")) +
        Triple("cache", "Temporary files", context.cacheDir)
    return folders.map { (name, label, dir) ->
        StorageUse(name, label, dir.walkBottomUp().filter { it.isFile }.sumOf { it.length() }, dir.listFiles()?.size ?: 0)
    }
}

actual fun clearStorage(folder: String) {
    val context = AndroidAppContext.applicationCtx
    val dir = if (folder == "cache") context.cacheDir else File(context.filesDir, folder)
    dir.listFiles()?.forEach { entry ->
        if (!File(entry, KEEP_MARKER).exists()) entry.deleteRecursively()
    }
}

actual fun deleteFile(path: String) {
    File(path).deleteRecursively()
}

actual fun readTextFile(path: String): String? = try { java.io.File(path).takeIf { it.exists() }?.readText() } catch (e: Exception) { null }

actual fun writeTextFile(path: String, text: String) {
    try { java.io.File(path).writeText(text) } catch (e: Exception) { android.util.Log.w("fileUtils", "Couldn't write $path", e) }
}
