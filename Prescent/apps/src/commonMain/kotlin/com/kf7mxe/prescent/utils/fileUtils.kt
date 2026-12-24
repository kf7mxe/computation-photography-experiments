package com.kf7mxe.prescent.utils

import com.lightningkite.kiteui.FileReference

/**
 * Copies [FileReference] objects to actual files in the app's cache directory
 * and returns the list of absolute file paths.
 *
 * This is needed because [FileReference] on Android wraps a [android.net.Uri]
 * which may be a content:// URI that cannot be read directly by native code.
 */
expect suspend fun copyFileReferencesToPaths(fileRefs: List<FileReference>): List<String>

/** Returns the text of the file at [path], or `null` if it doesn't exist or can't be read. */
expect fun readTextFile(path: String): String?

/** Writes [text] to the file at [path], replacing it; does nothing where there is no file system. */
expect fun writeTextFile(path: String, text: String)

/** Deletes the file or folder at [path], if there is one. */
expect fun deleteFile(path: String)

/** The file whose presence in a raw set's folder keeps the set from being cleared automatically. */
const val KEEP_MARKER = ".keep"

/** Storage one kind of capture uses: [label], its total [bytes], and how many sets or files it holds. */
data class StorageUse(val folder: String, val label: String, val bytes: Long, val count: Int)

/** Returns how much space each kind of capture kept by the app uses. */
expect fun storageUse(): List<StorageUse>

/** Deletes everything in the app's [folder] (as named in [StorageUse.folder]) except sets marked to keep. */
expect fun clearStorage(folder: String)
