package com.kf7mxe.prescent.views

import android.content.ContentValues
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import com.lightningkite.kiteui.views.AndroidAppContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.opencv.android.Utils
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import org.opencv.photo.Photo
import java.io.File
import java.io.FileOutputStream
import kotlin.math.min

actual suspend fun processNightSight(
    images: List<String>,
    algorithm: NightSightAlgorithm,
    useLuckyPreFilter: Boolean,
    luckyKeepFraction: Float,
    starTrail: Boolean,
    darkFramePath: String?,
    brightnessBoost: Float,
    maxPreviewSize: Int
): String? = withContext(Dispatchers.IO) {
    val context = AndroidAppContext.applicationCtx
    val isPreview = maxPreviewSize > 0
    Log.d("NightSight", "Processing ${images.size} frames, algo=$algorithm, lucky=$useLuckyPreFilter($luckyKeepFraction), starTrail=$starTrail")

    // Every Mat created below is released exactly once in finally, whatever path is taken.
    val live = java.util.Collections.newSetFromMap(java.util.IdentityHashMap<Mat, Boolean>())
    fun track(m: Mat): Mat = m.also { live.add(it) }
    fun trackAll(ms: List<Mat>): List<Mat> = ms.also { live.addAll(it) }

    try {
        // 1. Load frames
        val frames = trackAll(loadFrames(images, isPreview, maxPreviewSize))
        if (frames.size < 2) return@withContext null

        // 2. Load dark frame
        val darkFrame = loadDarkFrame(darkFramePath)?.let { track(it) }

        // 3. Align frames using MTB
        val aligned = trackAll(alignFrames(frames))
        var validFrames = aligned.filter { !it.empty() }
        if (validFrames.isEmpty()) {
            Log.w("NightSight", "All aligned frames empty, falling back to raw frames")
            validFrames = trackAll(frames.map { it.clone() })
        }

        // 4. Dark frame subtract
        val subtracted = trackAll(subtractDarkFrame(validFrames, darkFrame))
        if (subtracted.isEmpty()) {
            Log.e("NightSight", "No valid frames after subtraction, aborting")
            return@withContext null
        }

        // 5. Lucky pre-filter: select sharpest frames
        val workingFrames = if (useLuckyPreFilter && algorithm.supportsLuckyPreFilter) {
            trackAll(luckySelect(subtracted, luckyKeepFraction))
        } else subtracted

        // 6. Stack by algorithm
        val stacked = when (algorithm) {
            NightSightAlgorithm.AVERAGE -> {
                if (starTrail) stackMaxFrames(workingFrames)
                else stackAverageFrames(workingFrames)
            }
            NightSightAlgorithm.MEDIAN -> stackMedianFrames(workingFrames)
            NightSightAlgorithm.LAPLACIAN -> stackLaplacianFrames(workingFrames)
            NightSightAlgorithm.SIGMA_CLIP -> stackSigmaClipFrames(workingFrames)
        } ?: run {
            Log.e("NightSight", "Stacking returned null")
            return@withContext null
        }
        track(stacked)

        // 7. Brightness boost
        val brightened = track(boostBrightness(stacked, brightnessBoost))

        // 8. CLAHE local contrast enhancement
        val enhanced = track(applyClahe(brightened))

        // 9. Save
        saveResult(enhanced, isPreview, starTrail)
    } catch (e: Exception) {
        Log.e("NightSight", "Processing failed", e)
        null
    } finally {
        for (m in live) {
            try { m.release() } catch (_: Exception) {}
        }
    }
}

// ── Helper: Load frames ────────────────────────────────────────────

private fun loadFrames(images: List<String>, isPreview: Boolean, maxPreviewSize: Int): List<Mat> {
    val result = mutableListOf<Mat>()
    for (path in images) {
        val opts = BitmapFactory.Options()
        if (isPreview) {
            opts.inJustDecodeBounds = true
            val bm = if (path.startsWith("/")) BitmapFactory.decodeFile(path, opts)
            else AndroidAppContext.applicationCtx.contentResolver.openInputStream(Uri.parse(path))?.use { BitmapFactory.decodeStream(it, null, opts) }
            val w = opts.outWidth; val h = opts.outHeight
            var s = 1; while (w / s > maxPreviewSize || h / s > maxPreviewSize) s *= 2
            opts.inSampleSize = s; opts.inJustDecodeBounds = false
        }
        val bitmap = decodeBitmap(path, opts) ?: continue
        val rgba = Mat(); Utils.bitmapToMat(bitmap, rgba); bitmap.recycle()
        val rgb = Mat(); Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_BGRA2BGR); rgba.release()
        result.add(rgb)
    }
    return result
}

private fun decodeBitmap(path: String, opts: BitmapFactory.Options): Bitmap? {
    return if (path.startsWith("/")) BitmapFactory.decodeFile(path, opts)
    else AndroidAppContext.applicationCtx.contentResolver.openInputStream(Uri.parse(path))
        ?.use { BitmapFactory.decodeStream(it, null, opts) }
}

private fun loadDarkFrame(darkFramePath: String?): Mat? {
    if (darkFramePath == null) return null
    return try {
        val opts = BitmapFactory.Options()
        val bm = decodeBitmap(darkFramePath, opts) ?: return null
        val rgba = Mat(); Utils.bitmapToMat(bm, rgba); bm.recycle()
        val rgb = Mat(); Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_BGRA2BGR); rgba.release()
        Log.d("NightSight", "Dark frame loaded")
        rgb
    } catch (e: Exception) {
        Log.e("NightSight", "Dark frame load failed", e)
        null
    }
}

// ── Helper: MTB alignment ──────────────────────────────────────────

private fun alignFrames(frames: List<Mat>): List<Mat> {
    val aligner = Photo.createAlignMTB()
    val aligned = mutableListOf<Mat>().also { out -> frames.forEach { _ -> out.add(Mat()) } }
    try { aligner.process(frames, aligned) } catch (e: Exception) {
        Log.e("NightSight", "Alignment failed, using raw frames")
        frames.forEachIndexed { i, m -> aligned[i] = m.clone() }
    }
    return aligned
}

// ── Helper: Dark frame subtract ────────────────────────────────────

private fun subtractDarkFrame(validFrames: List<Mat>, darkFrame: Mat?): List<Mat> {
    if (darkFrame == null) return validFrames
    return validFrames.map { mat ->
        // Claude: preview frames are down-sampled but the dark frame is decoded full size
        val dark = if (darkFrame.size() == mat.size()) darkFrame
        else Mat().also { Imgproc.resize(darkFrame, it, mat.size(), 0.0, 0.0, Imgproc.INTER_AREA) }
        val sub = Mat()
        Core.subtract(mat, dark, sub)
        if (dark !== darkFrame) dark.release()
        sub
    }
}

// ── Lucky pre-filter: select sharpest frames ───────────────────────

private fun luckySelect(frames: List<Mat>, keepFraction: Float): List<Mat> {
    val n = (frames.size * keepFraction).toInt().coerceAtLeast(1)
    if (n >= frames.size) return frames

    data class Sharpness(val index: Int, val score: Double)
    val scores = frames.mapIndexed { idx, mat ->
        Sharpness(idx, computeSharpness(mat))
    }
    scores.sortedByDescending { it.score }.take(n).forEach {
        Log.d("NightSight", "Lucky selected frame ${it.index} score=${it.score}")
    }
    val selected = scores.sortedByDescending { it.score }.take(n).map { frames[it.index].clone() }
    Log.d("NightSight", "Lucky filter: ${frames.size} -> ${selected.size} frames")
    return selected
}

private fun computeSharpness(mat: Mat): Double {
    val gray = Mat()
    Imgproc.cvtColor(mat, gray, Imgproc.COLOR_BGR2GRAY)
    val lap = Mat()
    Imgproc.Laplacian(gray, lap, CvType.CV_64F)
    val m = Core.mean(lap)
    val meanV = m.`val`[0]
    val squared = Mat()
    Core.subtract(lap, Scalar(meanV), squared)
    Core.multiply(squared, squared, squared)
    val variance = Core.mean(squared).`val`[0]
    gray.release(); lap.release(); squared.release()
    return variance
}

// ── Stack: Average ─────────────────────────────────────────────────

private fun stackAverageFrames(frames: List<Mat>): Mat {
    val result = Mat.zeros(frames[0].size(), CvType.CV_32FC3)
    val floatMats = frames.map { mat ->
        val f = Mat(); mat.convertTo(f, CvType.CV_32FC3, 1.0 / 255.0); f
    }
    for (fm in floatMats) Core.add(result, fm, result)
    Core.multiply(result, Scalar(1.0 / frames.size), result)
    val result8 = Mat(); result.convertTo(result8, CvType.CV_8UC3, 255.0)
    floatMats.forEach { it.release() }; result.release()
    return result8
}

// ── Stack: Max (star trail) ────────────────────────────────────────

private fun stackMaxFrames(frames: List<Mat>): Mat {
    val result = frames[0].clone()
    for (i in 1 until frames.size) {
        Core.max(result, frames[i], result)
    }
    return result
}

// ── Stack: Median ──────────────────────────────────────────────────

private fun stackMedianFrames(frames: List<Mat>): Mat {
    val n = frames.size
    val h = frames[0].rows()
    val w = frames[0].cols()
    val result = Mat(h, w, CvType.CV_8UC3)
    // Claude: sort in bands of rows so the n-column work matrix stays a few MB instead of pixels × frames
    val bandRows = (4_000_000 / (w * n)).coerceIn(1, h)

    var y = 0
    while (y < h) {
        val rows = min(bandRows, h - y)
        val sorted = List(3) { Mat(rows * w, n, CvType.CV_8UC1) }
        for (j in 0 until n) {
            val band = frames[j].submat(y, y + rows, 0, w)
            val chans = mutableListOf<Mat>()
            Core.split(band, chans)
            for (c in 0 until 3) {
                val column = chans[c].reshape(1, rows * w)
                column.copyTo(sorted[c].col(j))
                column.release()
            }
            chans.forEach { it.release() }; band.release()
        }
        val medians = sorted.map { colMat ->
            Core.sort(colMat, colMat, Core.SORT_EVERY_ROW or Core.SORT_ASCENDING)
            val medianCol = colMat.col(n / 2)
            val flat = medianCol.clone()
            val plane = flat.reshape(1, rows)
            flat.release(); medianCol.release()
            plane
        }
        val bandOut = Mat()
        Core.merge(medians, bandOut)
        val target = result.rowRange(y, y + rows)
        bandOut.copyTo(target)
        target.release(); bandOut.release()
        medians.forEach { it.release() }; sorted.forEach { it.release() }
        y += rows
    }
    return result
}

// ── Stack: Laplacian Pyramid ───────────────────────────────────────

private fun stackLaplacianFrames(frames: List<Mat>): Mat {
    val levels = 4

    val floatMats = frames.map { mat ->
        val f = Mat(); mat.convertTo(f, CvType.CV_32FC3, 1.0 / 255.0); f
    }

    // Claude: catch releases these whatever step fails — releasing again on the success path is a no-op
    val intermediates = mutableListOf<Mat>()

    val result = try {
        // Build resize-based Laplacian pyramids and average each level
        val pyramids = floatMats.map { buildLaplacianPyramidResize(it, levels) }
        intermediates.addAll(pyramids.flatten())
        // Claude: averaging a linear pyramid level by level equals averaging the images, so reject outliers per level instead
        val blended = mutableListOf<Mat>()
        for (level in 0..levels) {
            val clipped = sigmaClippedMean(pyramids.map { it[level] })
            intermediates.add(clipped)
            blended.add(clipped)
        }

        // Reconstruct
        var current = blended.last().clone()
        intermediates.add(current)
        for (i in blended.size - 2 downTo 0) {
            val up = Mat()
            intermediates.add(up)
            Imgproc.resize(current, up, blended[i].size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
            val reconstructed = Mat()
            intermediates.add(reconstructed)
            Core.add(up, blended[i], reconstructed)
            current.release(); up.release()
            current = reconstructed
        }

        pyramids.forEach { level -> level.forEach { it.release() } }
        blended.forEach { it.release() }

        val result8 = Mat(); current.convertTo(result8, CvType.CV_8UC3, 255.0)
        current.release()
        result8
    } catch (e: Exception) {
        Log.e("NightSight", "Laplacian pyramid failed, falling back to average", e)
        intermediates.forEach { it.release() }
        floatMats.forEach { it.release() }
        return stackAverageFrames(frames)
    }

    floatMats.forEach { it.release() }
    return result
}

private fun buildLaplacianPyramidResize(mat: Mat, levels: Int): List<Mat> {
    val gaussian = mutableListOf<Mat>()
    gaussian.add(mat.clone())
    repeat(levels) {
        val prev = gaussian.last()
        val w = (prev.cols() + 1) / 2
        val h = (prev.rows() + 1) / 2
        val down = Mat()
        Imgproc.resize(prev, down, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
        gaussian.add(down)
    }
    val laplacian = mutableListOf<Mat>()
    for (i in 0 until gaussian.size - 1) {
        val up = Mat()
        Imgproc.resize(gaussian[i + 1], up, gaussian[i].size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
        val lap = Mat()
        Core.subtract(gaussian[i], up, lap)
        laplacian.add(lap)
        up.release()
    }
    laplacian.add(gaussian.last().clone())
    gaussian.forEach { it.release() }
    return laplacian
}

// ── Stack: Sigma-clipped mean ──────────────────────────────────────

private fun stackSigmaClipFrames(frames: List<Mat>): Mat {
    val floatMats = frames.map { mat ->
        val f = Mat(); mat.convertTo(f, CvType.CV_32FC3, 1.0 / 255.0); f
    }
    val clipped = sigmaClippedMean(floatMats)
    val result8 = Mat(); clipped.convertTo(result8, CvType.CV_8UC3, 255.0)
    floatMats.forEach { it.release() }; clipped.release()
    return result8
}

/**
 * Returns the per-pixel mean of [mats] (same size, `CV_32F`) after discarding samples further than
 * [sigmas] standard deviations from the mean. Pixels where every sample is rejected keep the plain mean.
 */
private fun sigmaClippedMean(mats: List<Mat>, sigmas: Double = 2.0): Mat {
    val n = mats.size.toDouble()
    val mean = Mat.zeros(mats[0].size(), mats[0].type())
    val meanSq = Mat.zeros(mats[0].size(), mats[0].type())
    val tmp = Mat()
    for (m in mats) {
        Core.add(mean, m, mean)
        Core.multiply(m, m, tmp)
        Core.add(meanSq, tmp, meanSq)
    }
    Core.multiply(mean, Scalar.all(1.0 / n), mean)
    Core.multiply(meanSq, Scalar.all(1.0 / n), meanSq)

    // threshold = sigmas * sqrt(max(E[x²] − mean², 0)) + small epsilon
    Core.multiply(mean, mean, tmp)
    Core.subtract(meanSq, tmp, meanSq)
    Core.max(meanSq, Scalar.all(0.0), meanSq)
    Core.sqrt(meanSq, meanSq)
    Core.multiply(meanSq, Scalar.all(sigmas), meanSq)
    Core.add(meanSq, Scalar.all(1e-4), meanSq)

    val sum = Mat.zeros(mean.size(), mean.type())
    val count = Mat.zeros(mean.size(), mean.type())
    val diff = Mat(); val keep = Mat(); val keepF = Mat()
    for (m in mats) {
        Core.absdiff(m, mean, diff)
        Core.compare(diff, meanSq, keep, Core.CMP_LE)
        keep.convertTo(keepF, mean.type(), 1.0 / 255.0)
        Core.multiply(m, keepF, tmp)
        Core.add(sum, tmp, sum)
        Core.add(count, keepF, count)
    }
    val result = Mat()
    Core.divide(sum, count, result)
    val none = Mat()
    Core.compare(count, Scalar.all(0.5), none, Core.CMP_LT)
    mean.copyTo(result, none)

    mean.release(); meanSq.release(); tmp.release(); sum.release(); count.release()
    diff.release(); keep.release(); keepF.release(); none.release()
    return result
}

// ── Brightness boost ───────────────────────────────────────────────

private fun boostBrightness(stacked: Mat, boost: Float): Mat {
    val f = Mat(); stacked.convertTo(f, CvType.CV_32F, 1.0 / 255.0)
    Core.multiply(f, Scalar(boost.toDouble()), f)
    Core.min(f, Scalar(1.0), f)
    val result = Mat(); f.convertTo(result, CvType.CV_8UC3, 255.0)
    f.release()
    return result
}

// ── CLAHE enhancement ──────────────────────────────────────────────

private fun applyClahe(mat: Mat): Mat {
    val lab = Mat()
    Imgproc.cvtColor(mat, lab, Imgproc.COLOR_BGR2Lab)
    val labCh = mutableListOf<Mat>(); Core.split(lab, labCh)
    val clahe = Imgproc.createCLAHE(2.0, Size(8.0, 8.0))
    clahe.apply(labCh[0], labCh[0])
    Core.merge(labCh, lab)
    val result = Mat(); Imgproc.cvtColor(lab, result, Imgproc.COLOR_Lab2BGR)
    mat.release(); lab.release(); labCh.forEach { it.release() }
    return result
}

// ── Save ───────────────────────────────────────────────────────────

private fun saveResult(enhanced: Mat, isPreview: Boolean, starTrail: Boolean): String? {
    val context = AndroidAppContext.applicationCtx
    val bitmap = Bitmap.createBitmap(enhanced.cols(), enhanced.rows(), Bitmap.Config.ARGB_8888)
    Utils.matToBitmap(enhanced, bitmap)

    val suffix = if (starTrail) "_trail" else ""
    val filename = "nightsight${suffix}_${System.currentTimeMillis()}.jpg"

    return if (isPreview) {
        val previewFile = File(context.cacheDir, filename)
        FileOutputStream(previewFile).use { bitmap.compress(Bitmap.CompressFormat.JPEG, 85, it) }
        bitmap.recycle()
        previewFile.absolutePath
    } else {
        try {
            saveToMediaStore(context, bitmap, filename)
        } catch (e: Exception) {
            Log.e("NightSight", "MediaStore save failed, saving to cache", e)
        }
        val cacheFile = File(context.cacheDir, filename)
        FileOutputStream(cacheFile).use { bitmap.compress(Bitmap.CompressFormat.JPEG, 95, it) }
        bitmap.recycle()
        cacheFile.absolutePath
    }
}

private fun saveToMediaStore(context: android.content.Context, bitmap: Bitmap, filename: String) {
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, filename)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/Prescent")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val uri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
        if (uri != null) {
            context.contentResolver.openOutputStream(uri)?.use { bitmap.compress(Bitmap.CompressFormat.JPEG, 95, it) }
            values.clear(); values.put(MediaStore.Images.Media.IS_PENDING, 0)
            context.contentResolver.update(uri, values, null, null)
        }
    } else {
        val dir = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES), "Prescent").also { it.mkdirs() }
        val f = File(dir, filename)
        FileOutputStream(f).use { bitmap.compress(Bitmap.CompressFormat.JPEG, 95, it) }
        android.media.MediaScannerConnection.scanFile(context, arrayOf(f.absolutePath), null, null)
    }
}
