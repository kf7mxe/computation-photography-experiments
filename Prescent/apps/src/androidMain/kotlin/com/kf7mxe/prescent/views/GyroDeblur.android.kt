package com.kf7mxe.prescent.views

import android.util.Log
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.io.File
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.tan

private const val TAG = "GyroDeblur"

/** A gyroscope trace written by [GyroRecorder.writeTrace]: readings are (time µs, x, y, z rad/s). */
private class Trace(val startUs: Double, val exposureUs: Double, val screenDegrees: Int, val hfovDegrees: Double, val samples: List<List<Double>>)

/** Returns the trace in [file], or `null` when it's missing or holds too little to judge the exposure by. */
private fun readTrace(file: File): Trace? {
    if (!file.exists()) return null
    val lines = file.readLines()
    val header = lines.filter { it.firstOrNull()?.isLetter() == true }.associate { it.substringBefore(' ') to it.substringAfter(' ') }
    val samples = lines.filter { it.firstOrNull()?.isLetter() == false }.map { l -> l.split(' ').map { it.toDouble() } }
    val trace = Trace(
        startUs = header["start"]?.toDouble() ?: return null,
        exposureUs = (header["exposure"]?.toDouble() ?: 0.0) * 1e6,
        screenDegrees = header["screen"]?.toInt() ?: 0,
        hfovDegrees = header["hfov"]?.toDouble() ?: 65.0,
        samples = samples,
    )
    if (header["realtime"] != "true") Log.w(TAG, "Camera clock isn't the gyroscope's; the shake timing may be off")
    val during = samples.count { it[0] in trace.startUs - 5_000..trace.startUs + trace.exposureUs + 5_000 }
    return trace.takeIf { it.exposureUs > 0 && during >= 3 }
}

/**
 * Returns how far, in radians, the camera's aim strayed from its average during the exposure recorded in
 * [trace], or `null` when there's no usable trace.
 */
internal fun shakeAngle(trace: File): Double? {
    val t = readTrace(trace) ?: return null
    return shakePath(t.samples, t.startUs, t.exposureUs, 1.0, t.screenDegrees).maxOf { maxOf(abs(it.x), abs(it.y)) }
}

/**
 * Returns the upright 8-bit RGB [photo] with the shake recorded in [trace] undone, or `null` when there's no usable
 * trace or the shake moved the image by less than about a pixel.
 *
 * Only turning is undone (it dominates handheld blur); sliding and rolling the phone, and the rolling shutter,
 * are ignored.
 */
internal fun deblurByGyro(photo: Mat, trace: File): Mat? {
    val t = readTrace(trace) ?: return null
    val focalPx = maxOf(photo.cols(), photo.rows()) / 2 / tan(Math.toRadians(t.hfovDegrees) / 2)
    val path = shakePath(t.samples, t.startUs, t.exposureUs, focalPx, t.screenDegrees)
    val spread = path.maxOf { maxOf(abs(it.x), abs(it.y)) }
    Log.d(TAG, "Exposure ${t.exposureUs / 1000} ms, f=${focalPx.toInt()} px, shake spread ${"%.1f".format(spread)} px")
    if (spread < 0.7) return null
    val kernel = kernelFromPath(path)
    // Claude: noise-to-signal ratio of the Wiener filter; lower sharpens harder but rings and amplifies noise
    return wienerDeconvolve(photo, kernel, 0.003).also { kernel.release() }
}

/**
 * Saves to the gallery the photo at [photoPath] with its recorded shake undone (or unchanged when it didn't
 * shake), and returns its path, or `null` on failure.
 */
internal fun gyroDeblur(photoPath: String): String? {
    val photo = loadUpright(photoPath, 0, 0) ?: return null
    val sharp = deblurByGyro(photo, gyroTraceFor(photoPath))
    val out = sharp ?: photo
    return previewOrSave(out, 0, "photo", photoPath).also { photo.release(); sharp?.release() }
}

/**
 * Returns where a still point moved in the upright photo, in pixels relative to its average position, sampled
 * every quarter millisecond of the exposure.
 */
private fun shakePath(samples: List<List<Double>>, startUs: Double, exposureUs: Double, focalPx: Double, screenDegrees: Int): List<Point> {
    // Claude: angular speeds (rad/s) around the phone's x and y axes, interpolated between gyro readings
    fun rate(t: Double, axis: Int): Double {
        val i = samples.indexOfFirst { it[0] >= t }
        if (i <= 0) return samples[if (i == 0) 0 else samples.lastIndex][axis]
        val a = samples[i - 1]; val b = samples[i]
        val f = (t - a[0]) / (b[0] - a[0]).coerceAtLeast(1.0)
        return a[axis] + f * (b[axis] - a[axis])
    }
    val stepUs = 250.0
    var ax = 0.0; var ay = 0.0
    val raw = mutableListOf<Point>()
    var t = startUs
    while (t <= startUs + exposureUs) {
        // Claude: turning about +y swings the view left, so the scene slides right; about +x it tilts up and the
        // scene slides down. In the phone's portrait frame that is (f·ay, f·ax); then turn it to the screen's frame.
        val u = focalPx * ay; val v = focalPx * ax
        raw += when (screenDegrees) {
            90 -> Point(v, -u)
            180 -> Point(-u, -v)
            270 -> Point(-v, u)
            else -> Point(u, v)
        }
        ax += rate(t, 1) * stepUs / 1e6
        ay += rate(t, 2) * stepUs / 1e6
        t += stepUs
    }
    val mx = raw.sumOf { it.x } / raw.size; val my = raw.sumOf { it.y } / raw.size
    return raw.map { Point(it.x - mx, it.y - my) }
}

/** Returns the blur kernel (`CV_32F`, summing to 1, centred) that [path] traces, spreading each point bilinearly. */
private fun kernelFromPath(path: List<Point>): Mat {
    val radius = ceil(path.maxOf { maxOf(abs(it.x), abs(it.y)) }).toInt() + 1
    val size = 2 * radius + 1
    val k = Array(size) { DoubleArray(size) }
    for (p in path) {
        val x = p.x + radius; val y = p.y + radius
        val x0 = floor(x).toInt(); val y0 = floor(y).toInt()
        val fx = x - x0; val fy = y - y0
        k[y0][x0] += (1 - fx) * (1 - fy); k[y0][x0 + 1] += fx * (1 - fy)
        k[y0 + 1][x0] += (1 - fx) * fy; k[y0 + 1][x0 + 1] += fx * fy
    }
    val mat = Mat(size, size, CvType.CV_32F)
    val total = k.sumOf { it.sum() }
    for (r in 0 until size) mat.put(r, 0, k[r].map { (it / total).toFloat() }.toFloatArray())
    return mat
}

/** Returns the 8-bit RGB [image] deconvolved by [kernel] with a Wiener filter of noise-to-signal ratio [nsr]. */
private fun wienerDeconvolve(image: Mat, kernel: Mat, nsr: Double): Mat {
    // Claude: mirrored padding keeps the image edges from ringing across the wrap-around of the FFT
    val pad = kernel.rows() * 2
    val rows = Core.getOptimalDFTSize(image.rows() + 2 * pad); val cols = Core.getOptimalDFTSize(image.cols() + 2 * pad)
    val padded = Mat()
    Core.copyMakeBorder(image, padded, pad, rows - image.rows() - pad, pad, cols - image.cols() - pad, Core.BORDER_REFLECT)

    // Claude: the kernel's centre goes to (0, 0), its other taps wrap around the edges
    val psf = Mat.zeros(rows, cols, CvType.CV_32F)
    val c = kernel.rows() / 2
    for (r in 0 until kernel.rows()) for (col in 0 until kernel.cols()) {
        val v = kernel.get(r, col)[0]
        if (v != 0.0) psf.put(Math.floorMod(r - c, rows), Math.floorMod(col - c, cols), v)
    }
    val k = Mat(); Core.dft(psf, k, Core.DFT_COMPLEX_OUTPUT)
    val power = Mat(); Core.mulSpectrums(k, k, power, 0, true)
    val parts = mutableListOf<Mat>(); Core.split(power, parts)
    val denom = parts[0]; Core.add(denom, Scalar.all(nsr), denom)

    val channels = mutableListOf<Mat>(); Core.split(padded, channels)
    val outChannels = channels.map { ch ->
        val f = Mat(); ch.convertTo(f, CvType.CV_32F, 1.0 / 255)
        val spectrum = Mat(); Core.dft(f, spectrum, Core.DFT_COMPLEX_OUTPUT)
        Core.mulSpectrums(spectrum, k, spectrum, 0, true)
        val reIm = mutableListOf<Mat>(); Core.split(spectrum, reIm)
        reIm.forEach { Core.divide(it, denom, it) }
        Core.merge(reIm, spectrum)
        val back = Mat(); Core.idft(spectrum, back, Core.DFT_SCALE + Core.DFT_REAL_OUTPUT)
        val out = Mat(); back.submat(Rect(pad, pad, image.cols(), image.rows())).convertTo(out, CvType.CV_8U, 255.0)
        (reIm + listOf(f, spectrum, back)).forEach { it.release() }
        out
    }
    val result = Mat(); Core.merge(outChannels, result)
    (channels + outChannels + parts + listOf(padded, psf, k, power)).forEach { it.release() }
    return result
}
