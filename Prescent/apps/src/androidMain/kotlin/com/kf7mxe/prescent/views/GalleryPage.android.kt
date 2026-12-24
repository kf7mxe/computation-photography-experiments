package com.kf7mxe.prescent.views

import android.content.ContentUris
import android.content.Intent
import android.database.ContentObserver
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.util.Log
import androidx.activity.result.ActivityResultLauncher
import androidx.activity.result.IntentSenderRequest
import androidx.activity.result.contract.ActivityResultContracts
import com.lightningkite.reactive.core.Reactive
import com.lightningkite.reactive.core.Signal
import com.lightningkite.kiteui.views.AndroidAppContext
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

actual fun loadBracketSetsFromDisk(): List<GalleryPage.BracketSet> {
    val filesDir = AndroidAppContext.applicationCtx.filesDir
    return listOf("brackets", "nightsight", "focusstack").flatMap { kind ->
        File(filesDir, kind).listFiles().orEmpty().filter { it.isDirectory }.mapNotNull { dir ->
            val images = dir.listFiles().orEmpty()
                .filter { it.isFile && it.extension.lowercase() in listOf("jpg", "jpeg", "png") }
                .sortedBy { it.name }
                .map { it.absolutePath }
            if (images.isNotEmpty()) GalleryPage.BracketSet(dir.name, images, dir.name.toLongOrNull() ?: 0L, kind) else null
        }
    }.sortedByDescending { it.timestamp }
}

actual fun deleteBracketSetFromDisk(bracketSet: GalleryPage.BracketSet) {
    File(AndroidAppContext.applicationCtx.filesDir, "${bracketSet.kind}/${bracketSet.folderName}").deleteRecursively()
}

actual fun loadPhotoSpheresFromDisk(): List<String> =
    File(AndroidAppContext.applicationCtx.filesDir, "spheres").listFiles()
        // Claude: a 3D sphere's right eye is opened through its left-eye file, see rightEyePath
        ?.filter { it.isFile && it.extension.lowercase() == "jpg" && !it.name.endsWith("_R.jpg") }
        ?.sortedByDescending { it.name }
        ?.map { it.absolutePath }
        ?: emptyList()

actual fun deletePhotoSphereFromDisk(path: String) {
    File(path).delete()
    rightEyePath(path)?.let { File(it).delete() }
}

private fun queryPrescentMedia(limit: Int?): List<SavedMedia> = try {
    val context = AndroidAppContext.applicationCtx
    val files = MediaStore.Files.getContentUri("external")
    // Claude: RELATIVE_PATH only exists from Android 10; older versions keep the full path in DATA
    val pathColumn = if (Build.VERSION.SDK_INT >= 29) MediaStore.MediaColumns.RELATIVE_PATH else MediaStore.MediaColumns.DATA
    val selection = "(${MediaStore.Files.FileColumns.MEDIA_TYPE} = ${MediaStore.Files.FileColumns.MEDIA_TYPE_IMAGE} OR " +
        "${MediaStore.Files.FileColumns.MEDIA_TYPE} = ${MediaStore.Files.FileColumns.MEDIA_TYPE_VIDEO}) AND $pathColumn LIKE ?"
    // Claude: MediaStore rejects LIMIT in the sort order from Android 11, so the loop stops early instead
    val order = "${MediaStore.MediaColumns.DATE_ADDED} DESC"
    context.contentResolver.query(
        files, arrayOf(
            MediaStore.MediaColumns._ID, MediaStore.Files.FileColumns.MEDIA_TYPE, MediaStore.MediaColumns.DISPLAY_NAME,
            MediaStore.Images.ImageColumns.DATE_TAKEN, MediaStore.MediaColumns.DATE_ADDED,
        ),
        selection, arrayOf("%Prescent%"), order
    )?.use { c ->
        buildList {
            while ((limit == null || size < limit) && c.moveToNext()) {
                val base = if (c.getInt(1) == MediaStore.Files.FileColumns.MEDIA_TYPE_VIDEO) MediaStore.Video.Media.EXTERNAL_CONTENT_URI
                    else MediaStore.Images.Media.EXTERNAL_CONTENT_URI
                // Claude: DATE_TAKEN is in milliseconds and may be missing; DATE_ADDED is in seconds
                val date = if (c.isNull(3)) c.getLong(4) * 1000 else c.getLong(3)
                add(SavedMedia(ContentUris.withAppendedId(base, c.getLong(0)).toString(), date, c.getString(2) ?: ""))
            }
        }
    } ?: emptyList()
} catch (e: Exception) {
    Log.w("GalleryPage", "Couldn't list saved media", e)
    emptyList()
}

actual fun loadSavedMedia(): List<SavedMedia> = queryPrescentMedia(null)

/** Returns the `content://` URI of the newest photo or video Prescent saved to the device gallery, or `null`. */
internal fun newestSavedMedia(): String? = queryPrescentMedia(1).firstOrNull()?.uri

private val latest: Signal<String?> by lazy {
    val signal = Signal<String?>(null)
    val main = Handler(Looper.getMainLooper())
    val queries = Executors.newSingleThreadExecutor()
    val queued = AtomicBoolean(false)
    // Claude: any app's photo fires the observer, so bursts collapse into one query, run off the main thread;
    // the signal only notifies when the newest Prescent item actually changed
    fun refresh() {
        if (queued.getAndSet(true)) return
        queries.execute {
            queued.set(false)
            val uri = newestSavedMedia()
            main.post { signal.value = uri }
        }
    }
    val observer = object : ContentObserver(main) {
        override fun onChange(selfChange: Boolean) = refresh()
    }
    val resolver = AndroidAppContext.applicationCtx.contentResolver
    resolver.registerContentObserver(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, true, observer)
    resolver.registerContentObserver(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, true, observer)
    refresh()
    signal
}

actual fun latestSavedMedia(): Signal<String?> = latest

actual fun openInPhotoViewer(uri: String) {
    val context = AndroidAppContext.activityCtx ?: return
    try {
        context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(uri)).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION))
    } catch (e: Exception) {
        Log.w("GalleryPage", "No app to open $uri", e)
    }
}

private fun mimeOf(uri: String) = if ("/video/" in uri) "video/*" else "image/*"

actual fun shareMedia(uri: String) {
    val context = AndroidAppContext.activityCtx ?: return
    val send = Intent(Intent.ACTION_SEND).setType(mimeOf(uri)).putExtra(Intent.EXTRA_STREAM, Uri.parse(uri))
        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    context.startActivity(Intent.createChooser(send, "Share"))
}

actual fun shareMediaList(uris: List<String>) {
    val context = AndroidAppContext.activityCtx ?: return
    val send = Intent(Intent.ACTION_SEND_MULTIPLE).setType(uris.map(::mimeOf).distinct().singleOrNull() ?: "*/*")
        .putParcelableArrayListExtra(Intent.EXTRA_STREAM, ArrayList(uris.map(Uri::parse)))
        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    context.startActivity(Intent.createChooser(send, "Share"))
}

actual fun deleteSavedMedia(uris: List<String>, onDone: () -> Unit) {
    val activity = AndroidAppContext.activityCtx ?: return
    val parsed = uris.map(Uri::parse)
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
        val request = MediaStore.createDeleteRequest(activity.contentResolver, parsed)
        lateinit var launcher: ActivityResultLauncher<IntentSenderRequest>
        launcher = activity.activityResultRegistry.register("prescent-delete", ActivityResultContracts.StartIntentSenderForResult()) {
            launcher.unregister()
            onDone()
        }
        launcher.launch(IntentSenderRequest.Builder(request).build())
    } else {
        // Claude: before Android 11 the app may delete what it saved itself; files from before a reinstall fail and stay
        parsed.forEach { uri ->
            try { activity.contentResolver.delete(uri, null, null) } catch (e: SecurityException) { Log.w("GalleryPage", "Couldn't delete $uri", e) }
        }
        onDone()
    }
}

actual fun editMedia(uri: String) {
    val context = AndroidAppContext.activityCtx ?: return
    val edit = Intent(Intent.ACTION_EDIT).setDataAndType(Uri.parse(uri), mimeOf(uri))
        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION)
    try {
        context.startActivity(Intent.createChooser(edit, "Edit in"))
    } catch (e: Exception) {
        Log.w("GalleryPage", "No app to edit $uri", e)
    }
}
