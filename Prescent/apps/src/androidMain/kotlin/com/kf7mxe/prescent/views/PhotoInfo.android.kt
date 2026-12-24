package com.kf7mxe.prescent.views

import android.content.ContentValues
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.ExifInterface
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import com.kf7mxe.prescent.utils.currentGallerySave
import com.lightningkite.kiteui.views.AndroidAppContext
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Locale
import java.util.TimeZone

private const val TAG = "PhotoInfo"

/**
 * EXIF tags that describe when, where and how a photo was taken, so they still hold for a photo made from it.
 *
 * Lens tags are missing: android.media.ExifInterface doesn't know them (androidx.exifinterface does).
 */
private val photoInfoTags = listOf(
    ExifInterface.TAG_DATETIME, ExifInterface.TAG_DATETIME_ORIGINAL, ExifInterface.TAG_DATETIME_DIGITIZED,
    ExifInterface.TAG_SUBSEC_TIME, ExifInterface.TAG_SUBSEC_TIME_ORIGINAL, ExifInterface.TAG_SUBSEC_TIME_DIGITIZED,
    ExifInterface.TAG_OFFSET_TIME, ExifInterface.TAG_OFFSET_TIME_ORIGINAL, ExifInterface.TAG_OFFSET_TIME_DIGITIZED,
    ExifInterface.TAG_GPS_VERSION_ID, ExifInterface.TAG_GPS_LATITUDE, ExifInterface.TAG_GPS_LATITUDE_REF,
    ExifInterface.TAG_GPS_LONGITUDE, ExifInterface.TAG_GPS_LONGITUDE_REF, ExifInterface.TAG_GPS_ALTITUDE,
    ExifInterface.TAG_GPS_ALTITUDE_REF, ExifInterface.TAG_GPS_TIMESTAMP, ExifInterface.TAG_GPS_DATESTAMP,
    ExifInterface.TAG_GPS_PROCESSING_METHOD, ExifInterface.TAG_GPS_DOP, ExifInterface.TAG_GPS_IMG_DIRECTION,
    ExifInterface.TAG_GPS_IMG_DIRECTION_REF, ExifInterface.TAG_GPS_SPEED, ExifInterface.TAG_GPS_SPEED_REF,
    ExifInterface.TAG_GPS_TRACK, ExifInterface.TAG_GPS_TRACK_REF, ExifInterface.TAG_GPS_MAP_DATUM,
    ExifInterface.TAG_MAKE, ExifInterface.TAG_MODEL, ExifInterface.TAG_F_NUMBER, ExifInterface.TAG_APERTURE_VALUE,
    ExifInterface.TAG_FOCAL_LENGTH, ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, ExifInterface.TAG_EXPOSURE_TIME,
    ExifInterface.TAG_ISO_SPEED_RATINGS, ExifInterface.TAG_EXPOSURE_BIAS_VALUE, ExifInterface.TAG_FLASH,
    ExifInterface.TAG_WHITE_BALANCE,
)

/**
 * Copies the date, place, camera and exposure EXIF tags of the photo at [source] (a path or `content://` URI)
 * into the JPEG file [jpeg], marks it upright and made by Prescent.
 *
 * Only the EXIF block is rewritten; other metadata such as Photo Sphere XMP and an Ultra HDR gain map stay as
 * they are. When [source] is `null` or unreadable, only the orientation and software tags are written.
 */
internal fun copyPhotoInfo(source: String?, jpeg: File) {
    try {
        val to = ExifInterface(jpeg.absolutePath)
        source?.let { openExif(AndroidAppContext.applicationCtx, it) }?.let { from ->
            for (tag in photoInfoTags) from.getAttribute(tag)?.let { to.setAttribute(tag, it) }
        }
        to.setAttribute(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL.toString())
        to.setAttribute(ExifInterface.TAG_SOFTWARE, "Prescent")
        to.saveAttributes()
    } catch (e: Exception) {
        Log.e(TAG, "Couldn't write photo info into ${jpeg.name}", e)
    }
}

/** Returns when the photo at [source] was taken, in milliseconds since the epoch: its EXIF date, else its file date, else now. */
private fun dateTaken(source: String?): Long {
    val exif = source?.let { openExif(AndroidAppContext.applicationCtx, it) }
    val date = exif?.getAttribute(ExifInterface.TAG_DATETIME_ORIGINAL)
    if (date != null) {
        val format = SimpleDateFormat("yyyy:MM:dd HH:mm:ss", Locale.US)
        exif.getAttribute(ExifInterface.TAG_OFFSET_TIME_ORIGINAL)?.let { format.timeZone = TimeZone.getTimeZone("GMT$it") }
        runCatching { format.parse(date) }.getOrNull()?.let { return it.time }
    }
    val modified = source?.takeIf { it.startsWith("/") }?.let { File(it).lastModified() } ?: 0L
    return if (modified > 0) modified else System.currentTimeMillis()
}

/**
 * Copies the JPEG [file] into the gallery as Pictures/[folder]/`file.name`, dated when the photo at [source] was
 * taken, and returns `true`, or `false` on failure.
 *
 * Inside a [withGallerySave] whose inputs include [source], the gallery gets a copy with its edit applied instead
 * ([file] stays as it is), and the new item's URI is recorded there.
 */
internal fun publishJpeg(file: File, folder: String, source: String?): Boolean {
    val save = currentGallerySave()
    val edit = save?.edit?.takeIf { source in save.inputs && it != PhotoEdit() }
    val edited = edit?.let { editedCopy(file, it, source) }
    val upload = edited ?: file
    val context = AndroidAppContext.applicationCtx
    return try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, file.name)
                put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/$folder")
                put(MediaStore.Images.Media.DATE_TAKEN, dateTaken(source))
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return false
            try {
                val out = resolver.openOutputStream(uri) ?: error("No output stream for $uri")
                out.use { upload.inputStream().use { input -> input.copyTo(out) } }
                values.clear(); values.put(MediaStore.Images.Media.IS_PENDING, 0)
                resolver.update(uri, values, null, null)
            } catch (e: Exception) {
                // Claude: otherwise the half-written row stays pending, hidden but taking up a name
                resolver.delete(uri, null, null)
                throw e
            }
            save?.savedUri = uri.toString()
        } else {
            // Claude: the URI only arrives later from the scanner, so savedUri stays unknown here
            val dir = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES), folder).also { it.mkdirs() }
            val copy = upload.copyTo(File(dir, file.name), overwrite = true)
            android.media.MediaScannerConnection.scanFile(context, arrayOf(copy.absolutePath), null, null)
        }
        true
    } catch (e: Exception) {
        Log.e(TAG, "Couldn't save ${file.name} to the gallery", e)
        false
    } finally {
        edited?.delete()
    }
}

/**
 * Returns a copy of the JPEG [file] with [edit] applied and the photo info of [source], under the same name in a
 * cache subfolder, or `null` on failure.
 */
private fun editedCopy(file: File, edit: PhotoEdit, source: String?): File? = try {
    val bitmap = BitmapFactory.decodeFile(file.absolutePath) ?: error("Couldn't decode")
    val edited = applyEdit(bitmap, edit)
    val copy = File(File(file.parentFile, "edited").also { it.mkdirs() }, file.name)
    FileOutputStream(copy).use { edited.compress(Bitmap.CompressFormat.JPEG, 95, it) }
    if (edited !== bitmap) edited.recycle()
    bitmap.recycle()
    copyPhotoInfo(source, copy)
    copy
} catch (e: Throwable) {
    // Claude: OutOfMemoryError too; the unedited photo is saved rather than none
    Log.e(TAG, "Couldn't edit ${file.name}; saving it unedited", e)
    null
}

/**
 * Saves [bitmap] as a JPEG in Pictures/Prescent, with the photo info of [source] (see [copyPhotoInfo]), and
 * returns the path of its cache copy, named after [namePrefix].
 *
 * A gain map attached to [bitmap] is kept, making the file an Ultra HDR JPEG.
 */
fun saveJpegToGallery(bitmap: Bitmap, namePrefix: String, source: String? = null): String {
    val file = File(AndroidAppContext.applicationCtx.cacheDir, "prescent_${namePrefix}_${System.currentTimeMillis()}.jpg")
    FileOutputStream(file).use { bitmap.compress(Bitmap.CompressFormat.JPEG, 95, it) }
    copyPhotoInfo(source, file)
    publishJpeg(file, "Prescent", source)
    return file.absolutePath
}
