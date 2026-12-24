package com.kf7mxe.prescent.views

import android.graphics.Bitmap
import android.util.Log
import com.lightningkite.kiteui.views.AndroidAppContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.opencv.android.Utils
import org.opencv.calib3d.Calib3d
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.io.File
import java.io.FileOutputStream
import kotlin.math.hypot

private const val TAG = "ExtraProcessor"

actual suspend fun processExtra(mode: ExtraMode, paths: List<String>, settings: ExtraSettings, maxSize: Int): ExtraResult? =
    withContext(Dispatchers.IO) {
        try {
            when (mode) {
                ExtraMode.LongExposure -> longExposure(paths, settings, maxSize)
                ExtraMode.Document -> scanDocument(paths, settings, maxSize)
                ExtraMode.Magnify -> magnifyMotion(paths, settings, maxSize)
            }
        } catch (e: Throwable) {
            Log.e(TAG, "$mode failed", e)
            null
        }
    }

/**
 * Returns the homography that maps pixels of [from] onto [to], or `null` when the images can't be matched or the
 * warp would move a corner by more than a quarter of the diagonal.
 */
internal fun homography(from: Mat, to: Mat): Mat? {
    val m = matchFeatures(from, to) ?: return null
    val h = Calib3d.findHomography(MatOfPoint2f(*m.left.toTypedArray()), MatOfPoint2f(*m.right.toTypedArray()), Calib3d.RANSAC, 4.0)
    if (h == null || h.empty()) return null
    val w = from.cols().toDouble(); val ht = from.rows().toDouble()
    val corners = MatOfPoint2f(Point(0.0, 0.0), Point(w, 0.0), Point(0.0, ht), Point(w, ht))
    val moved = MatOfPoint2f(); Core.perspectiveTransform(corners, moved, h)
    val worst = corners.toList().zip(moved.toList()).maxOf { (a, b) -> hypot(a.x - b.x, a.y - b.y) }
    corners.release(); moved.release()
    if (worst > 0.25 * hypot(w, ht)) { Log.w(TAG, "Rejected alignment moving a corner ${worst.toInt()} px"); h.release(); return null }
    return h
}

/**
 * Returns [src] smoothed while keeping the edges of [guide] (both single-channel `CV_32F`), per He et al.'s
 * guided filter; [eps] is the guide variance below which detail counts as flat.
 */
internal fun guidedFilter(guide: Mat, src: Mat, radius: Int, eps: Double): Mat {
    val k = Size(2.0 * radius + 1, 2.0 * radius + 1)
    fun box(m: Mat) = Mat().also { Imgproc.boxFilter(m, it, CvType.CV_32F, k) }
    fun product(a: Mat, b: Mat) = Mat().also { Core.multiply(a, b, it) }
    val meanI = box(guide); val meanP = box(src)
    val ip = product(guide, src); val meanIP = box(ip)
    val ii = product(guide, guide); val meanII = box(ii)
    val cov = product(meanI, meanP); Core.subtract(meanIP, cov, cov)
    val variance = product(meanI, meanI); Core.subtract(meanII, variance, variance)
    Core.add(variance, Scalar.all(eps), variance)
    val a = Mat(); Core.divide(cov, variance, a)
    val b = product(a, meanI); Core.subtract(meanP, b, b)
    val meanA = box(a); val meanB = box(b)
    val out = product(meanA, guide); Core.add(out, meanB, out)
    listOf(meanI, meanP, ip, meanIP, ii, meanII, cov, variance, a, b, meanA, meanB).forEach { it.release() }
    return out
}

/** Returns this 8-bit RGB image as linear light, `CV_32FC3` from 0 to 1. */
internal fun Mat.toLinear(): Mat {
    val f = Mat(); convertTo(f, CvType.CV_32FC3, 1.0 / 255)
    Core.pow(f, 2.2, f)
    return f
}

/** Returns this linear `CV_32FC3` image as 8-bit RGB. */
internal fun Mat.toGamma8(): Mat {
    val f = Mat(); Core.max(this, Scalar.all(0.0), f)
    Core.pow(f, 1 / 2.2, f)
    val out = Mat(); f.convertTo(out, CvType.CV_8UC3, 255.0)
    f.release()
    return out
}

/** Returns the luminance of a `CV_32FC3` RGB image. */
internal fun Mat.luminance(): Mat {
    val out = Mat()
    Core.transform(this, out, Mat(1, 3, CvType.CV_32F).apply { put(0, 0, 0.2126, 0.7152, 0.0722) })
    return out
}

/** Writes the 8-bit RGB [rgb] to a new cache JPEG and returns its path. */
internal fun cacheJpeg(rgb: Mat, name: String): String {
    val bmp = Bitmap.createBitmap(rgb.cols(), rgb.rows(), Bitmap.Config.ARGB_8888)
    Utils.matToBitmap(rgb, bmp)
    // Claude: a new name each time, so image views don't show a cached copy
    val file = File(AndroidAppContext.applicationCtx.cacheDir, "${name}_${System.nanoTime()}.jpg")
    FileOutputStream(file).use { bmp.compress(Bitmap.CompressFormat.JPEG, 90, it) }
    bmp.recycle()
    return file.absolutePath
}

/**
 * Copies the JPEG at [path] into the gallery unchanged, keeping its EXIF data, and returns the path of a cache
 * copy, or `null` on failure.
 */
internal fun saveFileToGallery(path: String, name: String): String? {
    // Claude: saveJpegToGallery re-encodes; for an untouched photo, copy the bytes instead so EXIF survives
    val copy = File(AndroidAppContext.applicationCtx.cacheDir, "prescent_${name}_${System.currentTimeMillis()}.jpg")
    try {
        File(path).copyTo(copy)
    } catch (e: Exception) {
        Log.e(TAG, "Couldn't copy $path", e)
        return null
    }
    return copy.absolutePath.takeIf { publishJpeg(copy, "Prescent", path) }
}

/**
 * Writes the 8-bit RGB [rgb] to the cache when [maxSize] is positive (a preview), otherwise to the gallery with
 * the photo info of [source].
 */
internal fun previewOrSave(rgb: Mat, maxSize: Int, name: String, source: String? = null): String? {
    if (maxSize > 0) return cacheJpeg(rgb, name)
    val bmp = Bitmap.createBitmap(rgb.cols(), rgb.rows(), Bitmap.Config.ARGB_8888)
    Utils.matToBitmap(rgb, bmp)
    return saveJpegToGallery(bmp, name, source).also { bmp.recycle() }
}
