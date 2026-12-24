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
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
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

    // Claude: each stage's input is released as soon as the next stage's output exists; the tracking set only
    // catches what's left when something fails or is cancelled part-way
    fun releaseAll(ms: List<Mat>) = ms.forEach { it.release() }

    try {
        // 1. Load frames; with gyro traces, the shakiest are dropped before loading
        val lucky = useLuckyPreFilter && algorithm.supportsLuckyPreFilter
        val steadiest = if (lucky) steadiestByGyro(images, luckyKeepFraction) else null
        val frames = loadFrames(steadiest ?: images, isPreview, maxPreviewSize, ::track)
        if (frames.size < 2) return@withContext null

        // 2. Load dark frame
        val darkFrame = loadDarkFrame(darkFramePath)?.let { track(it) }

        // 3. Align frames using MTB
        ensureActive()
        val aligned = trackAll(alignFrames(frames))
        var validFrames = aligned.filter { !it.empty() }
        if (validFrames.isEmpty()) {
            Log.w("NightSight", "All aligned frames empty, falling back to raw frames")
            validFrames = trackAll(frames.map { it.clone() })
        }
        releaseAll(frames); releaseAll(aligned.filter { it.empty() })

        // 4. Dark frame subtract
        ensureActive()
        val subtracted = trackAll(subtractDarkFrame(validFrames, darkFrame))
        if (subtracted !== validFrames) releaseAll(validFrames)
        darkFrame?.release()
        if (subtracted.isEmpty()) {
            Log.e("NightSight", "No valid frames after subtraction, aborting")
            return@withContext null
        }

        // 5. Lucky pre-filter: select sharpest frames
        ensureActive()
        val workingFrames = if (lucky && steadiest == null) luckySelect(subtracted, luckyKeepFraction) else subtracted
        releaseAll(subtracted.filter { it !in workingFrames })

        // 6. Stack by algorithm
        ensureActive()
        val stacked = when (algorithm) {
            NightSightAlgorithm.AVERAGE -> {
                if (starTrail) stackMaxFrames(workingFrames)
                else stackAverageFrames(workingFrames)
            }
            NightSightAlgorithm.MEDIAN -> stackMedianFrames(workingFrames)
            NightSightAlgorithm.LAPLACIAN -> stackLaplacianFrames(workingFrames)
            NightSightAlgorithm.SIGMA_CLIP -> stackSigmaClipFrames(workingFrames)
        }
        track(stacked)
        releaseAll(workingFrames)

        // 7. Brightness boost
        ensureActive()
        val brightened = track(boostBrightness(stacked, brightnessBoost))
        stacked.release()

        // 8. CLAHE local contrast enhancement (releases brightened)
        ensureActive()
        val enhanced = track(applyClahe(brightened))

        // 9. Save
        ensureActive()
        saveResult(enhanced, isPreview, starTrail, images.first())
    } catch (e: CancellationException) {
        throw e
    } catch (e: Throwable) {
        Log.e("NightSight", "Processing failed", e)
        null
    } finally {
        for (m in live) {
            try { m.release() } catch (_: Exception) {}
        }
    }
}

// ── Helper: Load frames ────────────────────────────────────────────

/** Returns the decoded, upright frames of [images], handing each to [track] as soon as it exists. */
private suspend fun loadFrames(images: List<String>, isPreview: Boolean, maxPreviewSize: Int, track: (Mat) -> Mat): List<Mat> {
    val result = mutableListOf<Mat>()
    for (path in images) {
        currentCoroutineContext().ensureActive()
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
        val rgb = Mat(); Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB); rgba.release()
        val degrees = openExif(AndroidAppContext.applicationCtx, path)?.let(::exifRotation) ?: 0
        result.add(track(rotateUpright(rgb, degrees)))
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
        val rgb = Mat(); Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB); rgba.release()
        Log.d("NightSight", "Dark frame loaded")
        rotateUpright(rgb, openExif(AndroidAppContext.applicationCtx, darkFramePath)?.let(::exifRotation) ?: 0)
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

/**
 * Returns the [keepFraction] of [images] during which the phone shook least, as their gyroscope traces recorded,
 * in their original order, or `null` when any image has no trace.
 *
 * Claude: in the dark, noise looks like sharp detail, so the gyroscope judges blur better than the pixels can.
 */
private fun steadiestByGyro(images: List<String>, keepFraction: Float): List<String>? {
    val shake = images.associateWith { shakeAngle(gyroTraceFor(it)) ?: return null }
    val n = (images.size * keepFraction).toInt().coerceIn(1, images.size)
    val kept = images.sortedBy { shake.getValue(it) }.take(n).toSet()
    Log.d("NightSight", "Gyro lucky filter: kept $n of ${images.size}; shake (mrad) " +
        images.joinToString { "%.2f%s".format(shake.getValue(it) * 1000, if (it in kept) "✓" else "") })
    return images.filter { it in kept }
}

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
    val selected = scores.sortedByDescending { it.score }.take(n).map { frames[it.index] }
    Log.d("NightSight", "Lucky filter: ${frames.size} -> ${selected.size} frames")
    return selected
}

private fun computeSharpness(mat: Mat): Double {
    val gray = Mat()
    Imgproc.cvtColor(mat, gray, Imgproc.COLOR_RGB2GRAY)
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

private suspend fun stackAverageFrames(frames: List<Mat>): Mat {
    val sum = Mat.zeros(frames[0].size(), CvType.CV_32FC3)
    try {
        for (frame in frames) {
            currentCoroutineContext().ensureActive()
            Imgproc.accumulate(frame, sum)
        }
        val result8 = Mat(); sum.convertTo(result8, CvType.CV_8UC3, 1.0 / frames.size)
        return result8
    } finally {
        sum.release()
    }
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

private suspend fun stackLaplacianFrames(frames: List<Mat>): Mat {
    val levels = 4
    val blended = try {
        // Claude: averaging a linear pyramid level by level equals averaging the images, so reject outliers per level instead
        sigmaClippedMean(frames.size) { k ->
            val f = Mat(); frames[k].convertTo(f, CvType.CV_32FC3, 1.0 / 255.0)
            buildLaplacianPyramidResize(f, levels).also { f.release() }
        }
    } catch (e: CancellationException) {
        throw e
    } catch (e: Exception) {
        Log.e("NightSight", "Laplacian pyramid failed, falling back to average", e)
        return stackAverageFrames(frames)
    }

    // Reconstruct
    var current = blended.last().clone()
    for (i in blended.size - 2 downTo 0) {
        val up = Mat()
        Imgproc.resize(current, up, blended[i].size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
        Core.add(up, blended[i], up)
        current.release()
        current = up
    }
    blended.forEach { it.release() }

    val result8 = Mat(); current.convertTo(result8, CvType.CV_8UC3, 255.0)
    current.release()
    return result8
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

private suspend fun stackSigmaClipFrames(frames: List<Mat>): Mat {
    val h = frames[0].rows()
    val w = frames[0].cols()
    val result = Mat(h, w, CvType.CV_8UC3)
    // Claude: in bands of rows, like stackMedianFrames, so only a band of each frame is ever held as float
    val bandRows = (4_000_000 / (w * frames.size)).coerceIn(1, h)
    try {
        var y = 0
        while (y < h) {
            val rows = min(bandRows, h - y)
            val clipped = sigmaClippedMean(frames.size) { k ->
                val band = frames[k].rowRange(y, y + rows)
                listOf(Mat().also { band.convertTo(it, CvType.CV_32FC3, 1.0 / 255.0); band.release() })
            }.single()
            val target = result.rowRange(y, y + rows)
            clipped.convertTo(target, CvType.CV_8UC3, 255.0)
            target.release(); clipped.release()
            y += rows
        }
    } catch (e: Throwable) {
        result.release()
        throw e
    }
    return result
}

/**
 * Returns the per-pixel mean of [count] samples after discarding values further than [sigmas] standard deviations
 * from the mean; pixels where every value is rejected keep the plain mean.
 *
 * [sample] makes sample `k` as a list of same-shaped `CV_32F` images (a frame, or its pyramid levels) and is called
 * twice per sample; the images are released after use, so only one sample is held at a time.
 */
private suspend fun sigmaClippedMean(count: Int, sigmas: Double = 2.0, sample: (Int) -> List<Mat>): List<Mat> {
    val n = count.toDouble()
    val mean = mutableListOf<Mat>(); val limit = mutableListOf<Mat>()
    val sum = mutableListOf<Mat>(); val kept = mutableListOf<Mat>()
    val tmp = Mat(); val diff = Mat(); val keep = Mat(); val keepF = Mat()
    try {
        for (k in 0 until count) {
            currentCoroutineContext().ensureActive()
            val s = sample(k)
            if (k == 0) for (m in s) {
                mean.add(Mat.zeros(m.size(), m.type())); limit.add(Mat.zeros(m.size(), m.type()))
                sum.add(Mat.zeros(m.size(), m.type())); kept.add(Mat.zeros(m.size(), m.type()))
            }
            for (i in s.indices) {
                Core.add(mean[i], s[i], mean[i])
                Core.multiply(s[i], s[i], tmp)
                Core.add(limit[i], tmp, limit[i])
            }
            s.forEach { it.release() }
        }
        // limit = sigmas * sqrt(max(E[x²] − mean², 0)) + small epsilon
        for (i in mean.indices) {
            Core.multiply(mean[i], Scalar.all(1.0 / n), mean[i])
            Core.multiply(limit[i], Scalar.all(1.0 / n), limit[i])
            Core.multiply(mean[i], mean[i], tmp)
            Core.subtract(limit[i], tmp, limit[i])
            Core.max(limit[i], Scalar.all(0.0), limit[i])
            Core.sqrt(limit[i], limit[i])
            Core.multiply(limit[i], Scalar.all(sigmas), limit[i])
            Core.add(limit[i], Scalar.all(1e-4), limit[i])
        }
        for (k in 0 until count) {
            currentCoroutineContext().ensureActive()
            val s = sample(k)
            for (i in s.indices) {
                Core.absdiff(s[i], mean[i], diff)
                Core.compare(diff, limit[i], keep, Core.CMP_LE)
                keep.convertTo(keepF, mean[i].type(), 1.0 / 255.0)
                Core.multiply(s[i], keepF, tmp)
                Core.add(sum[i], tmp, sum[i])
                Core.add(kept[i], keepF, kept[i])
            }
            s.forEach { it.release() }
        }
        return mean.indices.map { i ->
            val result = Mat()
            Core.max(kept[i], Scalar.all(1e-6), keepF)
            Core.divide(sum[i], keepF, result)
            Core.compare(kept[i], Scalar.all(0.5), keep, Core.CMP_LT)
            mean[i].copyTo(result, keep)
            result
        }
    } finally {
        (mean + limit + sum + kept).forEach { it.release() }
        tmp.release(); diff.release(); keep.release(); keepF.release()
    }
}

// ── Brightness boost ───────────────────────────────────────────────

/**
 * Returns [stacked] brightened by [boost], which is a multiplier on the displayed (gamma-encoded) values.
 *
 * Above `1`, shadows get nearly the full gain while highlights roll off smoothly to white (extended Reinhard
 * in linear light), so lights don't blow out the way a plain multiply clips them.
 */
private fun boostBrightness(stacked: Mat, boost: Float): Mat {
    val gain = Math.pow(boost.toDouble(), 2.2)
    val x = Mat(); stacked.convertTo(x, CvType.CV_32F, 1.0 / 255.0)
    Core.pow(x, 2.2, x)
    Core.multiply(x, Scalar.all(gain), x)
    if (gain > 1.0) extendedReinhard(x, white = gain)
    Core.min(x, Scalar.all(1.0), x)
    Core.pow(x, 1.0 / 2.2, x)
    val result = Mat(); x.convertTo(result, CvType.CV_8UC3, 255.0)
    x.release()
    return result
}

/**
 * Compresses the linear-light values of [x] in place with `x(1 + x/white²)/(1 + x)`.
 *
 * Dark values pass nearly unchanged, highlights roll off smoothly, and [white] maps exactly to `1`.
 */
internal fun extendedReinhard(x: Mat, white: Double) {
    val num = Mat(); Core.multiply(x, x, num, 1.0 / (white * white))
    Core.add(num, x, num)
    val den = Mat(); Core.add(x, Scalar.all(1.0), den)
    Core.divide(num, den, x)
    num.release(); den.release()
}

// ── CLAHE enhancement ──────────────────────────────────────────────

private fun applyClahe(mat: Mat): Mat {
    val lab = Mat()
    Imgproc.cvtColor(mat, lab, Imgproc.COLOR_RGB2Lab)
    val labCh = mutableListOf<Mat>(); Core.split(lab, labCh)
    val clahe = Imgproc.createCLAHE(2.0, Size(8.0, 8.0))
    clahe.apply(labCh[0], labCh[0])
    Core.merge(labCh, lab)
    val result = Mat(); Imgproc.cvtColor(lab, result, Imgproc.COLOR_Lab2RGB)
    mat.release(); lab.release(); labCh.forEach { it.release() }
    return result
}

// ── Save ───────────────────────────────────────────────────────────

private fun saveResult(enhanced: Mat, isPreview: Boolean, starTrail: Boolean, source: String): String? {
    val bitmap = Bitmap.createBitmap(enhanced.cols(), enhanced.rows(), Bitmap.Config.ARGB_8888)
    Utils.matToBitmap(enhanced, bitmap)
    val name = if (starTrail) "nightsight_trail" else "nightsight"
    val path = if (isPreview) {
        val previewFile = File(AndroidAppContext.applicationCtx.cacheDir, "${name}_${System.currentTimeMillis()}.jpg")
        FileOutputStream(previewFile).use { bitmap.compress(Bitmap.CompressFormat.JPEG, 85, it) }
        previewFile.absolutePath
    } else {
        // Claude: the frames are 8-bit JPEGs clipped at white, so no real highlight data exists; the gain map guesses it
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) attachGainmap(bitmap, null)
        saveJpegToGallery(bitmap, name, source)
    }
    bitmap.recycle()
    return path
}
