package com.kf7mxe.prescent.utils

import com.lightningkite.kiteui.FileReference

actual suspend fun copyFileReferencesToPaths(fileRefs: List<FileReference>): List<String> {
    // iOS not yet implemented
    return emptyList()
}

actual fun readTextFile(path: String): String? = null
actual fun writeTextFile(path: String, text: String) = Unit
actual fun deleteFile(path: String) = Unit
actual fun storageUse(): List<StorageUse> = emptyList()
actual fun clearStorage(folder: String) = Unit
