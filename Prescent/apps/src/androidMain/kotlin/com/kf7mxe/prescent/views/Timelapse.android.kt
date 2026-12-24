package com.kf7mxe.prescent.views

import android.util.Log
import com.lightningkite.kiteui.views.AndroidAppContext
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.job
import kotlinx.coroutines.withContext
import org.opencv.calib3d.Calib3d
import org.opencv.core.*
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import java.io.File
import kotlin.math.abs
import kotlin.math.atan2

private const val TAG = "Timelapse"

actual suspend fun processTimelapse(frames: List<String>, settings: TimelapseSettings, maxSize: Int): ExtraResult? =
    withContext(Dispatchers.IO) {
        try {
            timelapse(frames, settings, maxSize, coroutineContext.job)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            Log.e(TAG, "Timelapse failed", e)
            null
        }
    }

/**
 * Builds the clip in two passes: small gray copies first give each frame's brightness and its motion from the
 * frame before, then each frame is loaded again, evened out in brightness, moved onto the smoothed camera path
 * and written out.
 */
private fun timelapse(all: List<String>, settings: TimelapseSettings, maxSize: Int, job: Job): ExtraResult? {
    // Claude: the preview uses at most 90 evenly spaced frames so it stays quick for long captures
    val frames = if (maxSize > 0 && all.size > 90) List(90) { all[it * all.size / 90] } else all
    if (frames.size < 2) return null
    val brightness = DoubleArray(frames.size)
    val dx = DoubleArray(frames.size); val dy = DoubleArray(frames.size); val da = DoubleArray(frames.size)
    var previous: Mat? = null
    for ((i, path) in frames.withIndex()) {
        job.ensureActive()
        val rgb = loadUpright(path, 480, 0) ?: return null
        val gray = Mat(); Imgproc.cvtColor(rgb, gray, Imgproc.COLOR_RGB2GRAY); rgb.release()
        brightness[i] = Core.mean(gray).`val`[0]
        val prev = previous
        if (settings.stabilize && prev != null && prev.size() == gray.size()) {
            frameMotion(prev, gray)?.let { (x, y, a) -> dx[i] = x; dy[i] = y; da[i] = a }
        }
        prev?.release(); previous = gray
    }
    val small = previous!!.size()
    previous.release()

    // Claude: radii are in captured frames, so the preview's sparser frames use proportionally fewer
    val perFrame = frames.size.toDouble() / all.size
    val targetBrightness = movingAverage(brightness, (5 * perFrame).toInt().coerceAtLeast(1))
    // Claude: the camera path is the running sum of frame-to-frame motion; each frame moves by smoothed − actual
    val pathX = runningSum(dx); val pathY = runningSum(dy); val pathA = runningSum(da)
    val radius = (settings.smoothing * perFrame).toInt().coerceAtLeast(1)
    val smoothX = movingAverage(pathX, radius); val smoothY = movingAverage(pathY, radius); val smoothA = movingAverage(pathA, radius)

    val longSide = if (maxSize > 0) maxSize else 1920
    val scale = longSide.toDouble() / maxOf(small.width, small.height)
    // Claude: sizes divisible by 16 suit the video encoder
    val w = (small.width * scale).toInt() / 16 * 16; val h = (small.height * scale).toInt() / 16 * 16
    val margin = 0.1
    val zoom = 1 / (1 - 2 * margin)

    // Claude: separate folders, so saving doesn't delete the frames the preview is playing
    val stamp = System.currentTimeMillis()
    val outDir = if (maxSize > 0) {
        // Claude: each preview gets its own folder, as the page plays the newest finished one until this run replaces it
        val previews = File(AndroidAppContext.applicationCtx.cacheDir, "timelapse_preview")
        previews.listFiles().orEmpty().sortedBy { it.name }.dropLast(1).forEach { it.deleteRecursively() }
        File(previews, "$stamp")
    } else {
        File(AndroidAppContext.applicationCtx.cacheDir, "timelapse_video").also { it.deleteRecursively() }
    }
    outDir.mkdirs()
    val outFrames = mutableListOf<String>()
    val video = File(outDir, "timelapse_$stamp.mp4")
    val writer = if (maxSize > 0) null else Mp4Writer(video, w, h, settings.fps)
    try {
        for ((i, path) in frames.withIndex()) {
            job.ensureActive()
            val loaded = loadUpright(path, if (maxSize > 0) maxSize * 2 else 0, 0) ?: continue
            val frame = Mat(); Imgproc.resize(loaded, frame, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA); loaded.release()
            if (settings.deflicker && brightness[i] > 1) {
                frame.convertTo(frame, -1, (targetBrightness[i] / brightness[i]).coerceIn(0.67, 1.5))
            }
            if (settings.stabilize) {
                val k = w.toDouble() / small.width
                val tx = ((smoothX[i] - pathX[i]) * k).coerceIn(-margin * w, margin * w)
                val ty = ((smoothY[i] - pathY[i]) * k).coerceIn(-margin * h, margin * h)
                // Claude: getRotationMatrix2D turns the other way from the angles estimateAffinePartial2D reports
                val m = Imgproc.getRotationMatrix2D(Point(w / 2.0, h / 2.0), -Math.toDegrees(smoothA[i] - pathA[i]), zoom)
                m.put(0, 2, m.get(0, 2)[0] + zoom * tx)
                m.put(1, 2, m.get(1, 2)[0] + zoom * ty)
                Imgproc.warpAffine(frame, frame, m, frame.size(), Imgproc.INTER_LINEAR, Core.BORDER_REFLECT)
                m.release()
            }
            if (writer != null) writer.add(frame) else {
                val bgr = Mat(); Imgproc.cvtColor(frame, bgr, Imgproc.COLOR_RGB2BGR)
                val file = File(outDir, "${stamp}_%04d.jpg".format(i))
                Imgcodecs.imwrite(file.path, bgr, MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, 85))
                bgr.release()
                outFrames += file.absolutePath
            }
            frame.release()
        }
    } catch (e: Throwable) {
        // Claude: an unfinished preview folder must go, or the next run would keep it as the one being played
        if (writer == null) outDir.deleteRecursively()
        throw e
    } finally {
        writer?.finish()
    }
    val seconds = all.size.toFloat() / settings.fps
    val note = "${all.size} frames · ${"%.1f".format(seconds)} s at ${settings.fps} fps"
    if (writer == null) return ExtraResult(outFrames.firstOrNull(), frames = outFrames, note = note)
    val saved = saveVideoToGallery(video, all.first(), if (settings.stabilize) "hyperlapse" else "timelapse") ?: return null
    return ExtraResult(saved, note = "$note · saved as a video")
}

/** Returns the shift and turn (x, y, radians) that carry the gray image [from] onto [to], or `null` if unclear. */
private fun frameMotion(from: Mat, to: Mat): Triple<Double, Double, Double>? {
    val corners = MatOfPoint()
    Imgproc.goodFeaturesToTrack(from, corners, 300, 0.01, 15.0)
    if (corners.rows() < 10) { corners.release(); return null }
    val start = MatOfPoint2f(*corners.toArray()); corners.release()
    val end = MatOfPoint2f(); val status = MatOfByte(); val error = MatOfFloat()
    Video.calcOpticalFlowPyrLK(from, to, start, end, status, error)
    val ok = status.toArray()
    val a = start.toArray().filterIndexed { i, _ -> ok[i].toInt() == 1 }
    val b = end.toArray().filterIndexed { i, _ -> ok[i].toInt() == 1 }
    listOf(start, end, status, error).forEach { it.release() }
    if (a.size < 10) return null
    val m = Calib3d.estimateAffinePartial2D(MatOfPoint2f(*a.toTypedArray()), MatOfPoint2f(*b.toTypedArray()))
    if (m == null || m.empty()) return null
    val result = Triple(m.get(0, 2)[0], m.get(1, 2)[0], atan2(m.get(1, 0)[0], m.get(0, 0)[0]))
    m.release()
    // Claude: a jump of a third of the frame is a failed match, not real motion
    return result.takeIf { abs(it.first) < from.cols() / 3.0 && abs(it.second) < from.rows() / 3.0 }
}

private fun runningSum(values: DoubleArray): DoubleArray {
    var sum = 0.0
    return DoubleArray(values.size) { sum += values[it]; sum }
}

/** Returns [values] averaged over [radius] entries either side, fewer at the ends. */
private fun movingAverage(values: DoubleArray, radius: Int) = DoubleArray(values.size) { i ->
    val from = maxOf(0, i - radius); val to = minOf(values.lastIndex, i + radius)
    (from..to).sumOf { values[it] } / (to - from + 1)
}
