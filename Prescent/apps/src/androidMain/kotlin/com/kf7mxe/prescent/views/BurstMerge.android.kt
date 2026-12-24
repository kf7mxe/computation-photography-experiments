package com.kf7mxe.prescent.views

import android.util.Log
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import kotlin.math.roundToInt

private const val TAG = "BurstMerge"

/**
 * Merges the burst [paths] into one photo of their centre enlarged [zoom] times, saves it to the gallery as
 * [name], and returns its path, or `null` on failure.
 *
 * Frames are aligned to the sharpest one to a fraction of a pixel and averaged on the finer grid, so at `1` the
 * merge lowers noise and above it the hand-shake shifts between frames add real detail. Frames much blurrier than
 * the sharpest are left out, and pixels where something moved count for little, so moving subjects don't ghost.
 */
internal fun mergeBurst(paths: List<String>, zoom: Double, sharpen: Double, name: String): String? {
    fun crop(path: String): Mat? {
        val full = loadUpright(path, 0, 0) ?: return null
        val w = (full.cols() / zoom).roundToInt(); val h = (full.rows() / zoom).roundToInt()
        return full.submat(Rect((full.cols() - w) / 2, (full.rows() - h) / 2, w, h)).clone().also { full.release() }
    }
    // Claude: only small grey copies stay in memory; each frame is decoded again when merged, as a whole burst
    // held at once would need over a gigabyte
    var cropSize: Size? = null
    var alignScale = 1.0
    val grays = paths.map { path ->
        val c = crop(path) ?: return null
        cropSize = c.size()
        // Claude: alignment runs on at most ~2000 px wide luminance; its warp is scaled back up afterwards
        alignScale = minOf(1.0, 2000.0 / c.cols())
        val g = Mat(); Imgproc.cvtColor(c, g, Imgproc.COLOR_RGB2GRAY)
        c.release()
        Imgproc.resize(g, g, Size(), alignScale, alignScale, Imgproc.INTER_AREA)
        g.convertTo(g, CvType.CV_32F, 1.0 / 255)
        g
    }
    if (grays.isEmpty()) return null
    val sharpness = grays.map(::sharpness)
    val refIndex = sharpness.indices.maxBy { sharpness[it] }
    val outSize = Size(cropSize!!.width * zoom, cropSize!!.height * zoom)

    val refUpGray = Mat().also { ref ->
        val refCrop = crop(paths[refIndex]) ?: return null
        val g = Mat(); Imgproc.cvtColor(refCrop, g, Imgproc.COLOR_RGB2GRAY)
        refCrop.release()
        Imgproc.resize(g, ref, outSize, 0.0, 0.0, Imgproc.INTER_CUBIC)
        ref.convertTo(ref, CvType.CV_32F, 1.0 / 255)
        g.release()
    }
    val sum = Mat.zeros(outSize, CvType.CV_32FC3)
    val weights = Mat.zeros(outSize, CvType.CV_32FC1)
    var used = 0
    for (i in paths.indices) {
        if (sharpness[i] < 0.6 * sharpness[refIndex]) { Log.d(TAG, "Leaving out blurry frame $i"); continue }
        val warp = if (i == refIndex) Mat.eye(2, 3, CvType.CV_32F) else align(grays[refIndex], grays[i]) ?: continue
        // Claude: warp maps reference pixels to frame pixels at alignScale; output pixel p is reference pixel p / zoom
        for (r in 0..1) {
            for (c in 0..1) warp.put(r, c, warp.get(r, c)[0] / zoom)
            warp.put(r, 2, warp.get(r, 2)[0] / alignScale)
        }
        val frame = crop(paths[i]) ?: continue
        val linear = frame.toLinear(); frame.release()
        val up = Mat()
        Imgproc.warpAffine(linear, up, warp, outSize, Imgproc.INTER_LANCZOS4 + Imgproc.WARP_INVERSE_MAP, Core.BORDER_REFLECT)
        linear.release(); warp.release()
        // Claude: weight falls off where the frame differs from the reference, i.e. where something moved
        val weight = up.luminance()
        Core.pow(weight, 1 / 2.2, weight)
        Core.absdiff(weight, refUpGray, weight)
        Imgproc.GaussianBlur(weight, weight, Size(0.0, 0.0), 1.5 * zoom)
        Core.multiply(weight, weight, weight, -1.0 / (2 * 0.04 * 0.04))
        Core.exp(weight, weight)
        val weight3 = Mat(); Core.merge(listOf(weight, weight, weight), weight3)
        Core.multiply(up, weight3, up)
        Core.add(sum, up, sum)
        Core.add(weights, weight, weights)
        up.release(); weight.release(); weight3.release()
        used++
    }
    grays.forEach { it.release() }; refUpGray.release()
    val weights3 = Mat(); Core.merge(listOf(weights, weights, weights), weights3)
    Core.divide(sum, weights3, sum)
    weights.release(); weights3.release()
    Log.d(TAG, "Merged $used of ${paths.size} frames at ${zoom}x into ${sum.cols()}x${sum.rows()}, reference $refIndex")

    if (sharpen > 0) {
        val blur = Mat(); Imgproc.GaussianBlur(sum, blur, Size(0.0, 0.0), 0.8 * zoom)
        Core.addWeighted(sum, 1 + sharpen, blur, -sharpen, 0.0, sum)
        blur.release()
    }
    val out = sum.toGamma8(); sum.release()
    return previewOrSave(out, 0, name, paths[refIndex]).also { out.release() }
}

/** Returns the affine warp from [ref] pixels to [frame] pixels, found to a fraction of a pixel, or `null`. */
private fun align(ref: Mat, frame: Mat): Mat? {
    val shift = Imgproc.phaseCorrelate(ref, frame)
    val warp = Mat.eye(2, 3, CvType.CV_32F)
    // Claude: coarse first at half size, then refined at full size
    val half = { m: Mat -> Mat().also { Imgproc.resize(m, it, Size(), 0.5, 0.5, Imgproc.INTER_AREA) } }
    val refHalf = half(ref); val frameHalf = half(frame)
    return try {
        warp.put(0, 2, shift.x / 2); warp.put(1, 2, shift.y / 2)
        Video.findTransformECC(refHalf, frameHalf, warp, Video.MOTION_AFFINE,
            TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 40, 1e-5), Mat(), 5)
        warp.put(0, 2, warp.get(0, 2)[0] * 2); warp.put(1, 2, warp.get(1, 2)[0] * 2)
        Video.findTransformECC(ref, frame, warp, Video.MOTION_AFFINE,
            TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 15, 1e-6), Mat(), 5)
        warp
    } catch (e: Exception) {
        Log.w(TAG, "Couldn't align a frame: ${e.message}")
        warp.release(); null
    } finally {
        refHalf.release(); frameHalf.release()
    }
}

private fun sharpness(gray: Mat): Double {
    val lap = Mat(); Imgproc.Laplacian(gray, lap, CvType.CV_32F)
    val mean = MatOfDouble(); val std = MatOfDouble()
    Core.meanStdDev(lap, mean, std)
    lap.release()
    return std.toArray()[0]
}
