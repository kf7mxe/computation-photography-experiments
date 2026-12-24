package com.kf7mxe.prescent.views

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.os.Build
import com.lightningkite.kiteui.views.AndroidAppContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

actual suspend fun editedPreview(path: String, edit: PhotoEdit): String? = withContext(Dispatchers.IO) {
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeFile(path, bounds)
    var sample = 1
    while (maxOf(bounds.outWidth, bounds.outHeight) / (sample * 2) >= 1600) sample *= 2
    val bitmap = BitmapFactory.decodeFile(path, BitmapFactory.Options().apply { inSampleSize = sample })
        ?: return@withContext null
    val edited = applyEdit(bitmap, edit)
    val file = File(AndroidAppContext.applicationCtx.cacheDir, "edit_preview_${System.nanoTime()}.jpg")
    FileOutputStream(file).use { edited.compress(Bitmap.CompressFormat.JPEG, 85, it) }
    bitmap.recycle(); edited.recycle()
    file.absolutePath
}

/**
 * Returns a new bitmap of this [bitmap] with [edit] applied (see [PhotoEdit]).
 *
 * A gain map on [bitmap] gets the same edit, so the result stays an Ultra HDR image.
 */
internal fun applyEdit(bitmap: Bitmap, edit: PhotoEdit): Bitmap {
    val out = editPixels(bitmap, edit)
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
        // Claude: before Android 15, createBitmap drops the gain map, so it's edited and reattached here
        bitmap.gainmap?.let { gainmap ->
            gainmap.gainmapContents = editPixels(gainmap.gainmapContents, edit)
            out.gainmap = gainmap
        }
    }
    return out
}

private fun editPixels(bitmap: Bitmap, edit: PhotoEdit): Bitmap {
    val turned = Bitmap.createBitmap(
        bitmap, 0, 0, bitmap.width, bitmap.height,
        Matrix().apply { setRotate(edit.rotation90 * 90f + edit.straightenDegrees) }, true,
    )
    val sideways = edit.rotation90.mod(2) == 1
    val w = (if (sideways) bitmap.height else bitmap.width).toDouble()
    val h = (if (sideways) bitmap.width else bitmap.height).toDouble()
    // Claude: the largest w×h-shaped rectangle that fits inside the w×h photo tilted by the straightening angle
    val angle = Math.toRadians(abs(edit.straightenDegrees.toDouble()))
    val fit = min(w / (w * cos(angle) + h * sin(angle)), h / (w * sin(angle) + h * cos(angle)))
    var cropW = w * fit
    var cropH = h * fit
    edit.aspect?.let { long ->
        val ratio = if (w >= h) long.toDouble() else 1 / long.toDouble()
        if (cropW / cropH > ratio) cropW = cropH * ratio else cropH = cropW / ratio
    }
    val outW = (cropW / edit.zoom).roundToInt().coerceIn(1, turned.width)
    val outH = (cropH / edit.zoom).roundToInt().coerceIn(1, turned.height)
    val cropped = Bitmap.createBitmap(turned, (turned.width - outW) / 2, (turned.height - outH) / 2, outW, outH)
    if (cropped !== turned && turned !== bitmap) turned.recycle()
    return cropped
}
