package com.kf7mxe.prescent.views

import android.util.Log
import org.opencv.core.*
import org.opencv.imgproc.Imgproc

private const val TAG = "LongExposure"

/**
 * Returns the burst [paths] blended into one long exposure: the average in linear light, like a real long
 * exposure, or with [ExtraSettings.lighten] the brightest value, for light trails.
 *
 * Frames are aligned on the middle frame first when [ExtraSettings.align] is set, so handheld bursts keep still
 * things sharp. Edges that only some frames cover are averaged over those frames, so no black border appears.
 */
internal fun longExposure(paths: List<String>, settings: ExtraSettings, maxSize: Int): ExtraResult? {
    val refPath = paths[paths.size / 2]
    val ref = loadUpright(refPath, maxSize, 0) ?: return null
    val size = ref.size()
    val sum = Mat.zeros(size, CvType.CV_32FC3)
    val coverage = Mat.zeros(size, CvType.CV_32FC1)
    var used = 0
    for (path in paths) {
        val frame = if (path == refPath) ref.clone() else loadUpright(path, maxSize, 0)?.let { f ->
            if (f.size() == size) f else Mat().also { Imgproc.resize(f, it, size); f.release() }
        } ?: continue
        val linear = frame.toLinear()
        val cover = Mat(size, CvType.CV_32FC1, Scalar.all(1.0))
        if (settings.align && path != refPath) {
            val h = homography(frame, ref)
            if (h == null) {
                Log.w(TAG, "Skipping $path: couldn't align it")
                frame.release(); linear.release(); cover.release()
                continue
            }
            Imgproc.warpPerspective(linear, linear, h, size)
            Imgproc.warpPerspective(cover, cover, h, size, Imgproc.INTER_NEAREST)
            h.release()
        }
        if (settings.lighten) Core.max(sum, linear, sum) else Core.add(sum, linear, sum)
        Core.add(coverage, cover, coverage)
        frame.release(); linear.release(); cover.release()
        used++
    }
    ref.release()
    Log.d(TAG, "Blended $used of ${paths.size} frames, lighten=${settings.lighten}")
    if (!settings.lighten) {
        Core.max(coverage, Scalar.all(1.0), coverage)
        val coverage3 = Mat(); Core.merge(listOf(coverage, coverage, coverage), coverage3)
        Core.divide(sum, coverage3, sum)
        coverage3.release()
    }
    coverage.release()
    val out = sum.toGamma8(); sum.release()
    val path = previewOrSave(out, maxSize, "longexposure", refPath); out.release()
    val note = if (used < paths.size) "${paths.size - used} frame(s) couldn't be aligned and were left out" else null
    return ExtraResult(path, note = note)
}
