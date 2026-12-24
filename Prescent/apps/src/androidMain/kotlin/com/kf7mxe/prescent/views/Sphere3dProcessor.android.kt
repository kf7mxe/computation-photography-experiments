package com.kf7mxe.prescent.views

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.media.ExifInterface
import android.util.Log
import com.lightningkite.kiteui.views.AndroidAppContext
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.job
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import kotlin.math.abs
import kotlin.math.atan
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.tan

/*
 * Claude: omnidirectional stereo from one camera swung on a circle. A camera at yaw ψ looking through the column
 * at angle α off centre sees direction ψ+α along a ray that passes r·sin α to one side of the circle's centre, so
 * columns right of centre (α > 0) form the left eye and columns left of centre the right eye. Each output column
 * blends the two frames whose yaw brackets lon − α.
 */
actual suspend fun processSphere3d(frameDir: String, eyeAngleDeg: Double, maxPreviewSize: Int): Sphere3dResult? =
    withContext(Dispatchers.IO) {
        try {
            buildStereoSphere(File(frameDir), eyeAngleDeg, maxPreviewSize > 0, coroutineContext.job)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            // Claude: Throwable, so running out of memory at full size reports a failure instead of crashing the app
            Log.e("Sphere3d", "Processing failed", e)
            null
        }
    }

private class Shot(val file: File, val yaw: Double, val axes: DoubleArray)

private class Frame(val pixels: IntArray, val width: Int, val height: Int)

private fun buildStereoSphere(dir: File, eyeAngleDeg: Double, isPreview: Boolean, job: Job): Sphere3dResult? {
    // orientations.txt: "fov <long-side degrees>", then "<file> <azimuth> <pitch> <roll>" per frame
    val lines = File(dir, "orientations.txt").readLines().filter { it.isNotBlank() }
    val fovDeg = lines.first().split(" ")[1].toDouble()
    val raw = lines.drop(1).map { it.split(" ") }
    if (raw.size < 20) return null
    val refAz = raw[0][1].toFloat()

    // Unwrap the heading so a full turn reads 0..360 (or 0..-360), then keep one turn in increasing yaw order
    var yaw = 0.0
    var previousAz = refAz
    val unwrapped = raw.map { p ->
        val az = p[1].toFloat()
        yaw += wrapDegrees(az - previousAz); previousAz = az
        Shot(File(dir, p[0]), yaw, cameraAxes(az - refAz, p[2].toFloat(), p[3].toFloat()))
    }
    val shots = unwrapped.filter { abs(it.yaw) < 359.5 }
        .sortedBy { it.yaw }
        .distinctBy { Math.round(it.yaw * 20) }  // drop frames taken while standing still
    val span = abs(shots.last().yaw - shots.first().yaw)
    val maxGap = shots.zipWithNext { a, b -> b.yaw - a.yaw }.max()
    Log.d("Sphere3d", "${shots.size} frames over ${"%.0f".format(span)}°, largest gap ${"%.1f".format(maxGap)}°, eye angle $eyeAngleDeg°")
    if (span < 300) return null

    val sampleSize = if (isPreview) 2 else 1
    fun load(shot: Shot): Frame {
        job.ensureActive()
        val bmp = decodeSharp(shot.file.path, sampleSize, sharpen = !isPreview) ?: error("Can't decode ${shot.file.name}")
        val pixels = IntArray(bmp.width * bmp.height)
        bmp.getPixels(pixels, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        return Frame(pixels, bmp.width, bmp.height).also { bmp.recycle() }
    }

    var current: Frame? = load(shots.first())
    val frameW = current!!.width; val frameH = current.height
    val f = (maxOf(frameW, frameH) / 2.0) / tan(Math.toRadians(fovDeg / 2))
    val cx = frameW / 2.0; val cy = frameH / 2.0

    val eqW = if (isPreview) 2048 else 4096; val eqH = eqW / 2
    // Only the band the frames can reach is stored
    val maxPitch = shots.maxOf { abs(Math.toDegrees(kotlin.math.asin(it.axes[7].coerceIn(-1.0, 1.0)))) }
    val latMax = (Math.toDegrees(atan(maxOf(cx, cy) / f)) + maxPitch + 3).coerceAtMost(89.0)
    val bandTop = ((90 - latMax) / 180 * eqH).toInt(); val bandH = eqH - 2 * bandTop
    val sinLat = DoubleArray(bandH); val cosLat = DoubleArray(bandH)
    for (r in 0 until bandH) {
        val lat = Math.PI / 2 - (bandTop + r).toDouble() / eqH * Math.PI
        sinLat[r] = sin(lat); cosLat[r] = cos(lat)
    }
    val eyes = listOf(eyeAngleDeg, -eyeAngleDeg)
    // Claude: 0 (transparent) marks pixels no strip reached, so the flat fill shows through there
    val outputs = eyes.map { IntArray(eqW * bandH) }
    val rowFilled = BooleanArray(bandH)

    // Returns the colour frame [fr] sees along world direction d, or null if d is outside it
    fun sample(fr: Frame, axes: DoubleArray, dx: Double, dy: Double, dz: Double): Int? {
        val c2 = axes[6] * dx + axes[7] * dy + axes[8] * dz
        if (c2 <= 0.1) return null
        val u = cx + f * (axes[0] * dx + axes[1] * dy + axes[2] * dz) / c2
        val v = cy + f * (axes[3] * dx + axes[4] * dy + axes[5] * dz) / c2
        if (u < 0 || v < 0 || u >= fr.width - 1 || v >= fr.height - 1) return null
        val x0 = u.toInt(); val y0 = v.toInt(); val tx = u - x0; val ty = v - y0
        val i = y0 * fr.width + x0
        return lerpColor(lerpColor(fr.pixels[i], fr.pixels[i + 1], tx), lerpColor(fr.pixels[i + fr.width], fr.pixels[i + fr.width + 1], tx), ty)
    }

    for (k in shots.indices) {
        val a = shots[k]
        val isLast = k == shots.lastIndex
        val b = if (isLast) shots.first() else shots[k + 1]
        val frameA = current!!
        // Claude: the last bracket decodes the first frame again rather than keeping a third frame in memory all along
        val next = load(b)
        // The last bracket closes the loop back to the first frame, one turn later
        val yawA = a.yaw; val yawB = if (isLast) b.yaw + 360 else b.yaw
        for ((e, eye) in eyes.withIndex()) {
            val out = outputs[e]
            val cStart = ceil((yawA + eye + 180) / 360 * eqW).toInt()
            val cEnd = ceil((yawB + eye + 180) / 360 * eqW).toInt()
            for (c in cStart until cEnd) {
                val lon = c * 360.0 / eqW - 180
                val t = ((lon - eye) - yawA) / (yawB - yawA)
                val sinLon = sin(Math.toRadians(lon)); val cosLon = cos(Math.toRadians(lon))
                val col = Math.floorMod(c, eqW)
                for (r in 0 until bandH) {
                    val dx = sinLon * cosLat[r]; val dy = sinLat[r]; val dz = cosLon * cosLat[r]
                    val pa = sample(frameA, a.axes, dx, dy, dz)
                    val pb = sample(next, b.axes, dx, dy, dz)
                    val color = when {
                        pa != null && pb != null -> lerpColor(pa, pb, t)
                        else -> pa ?: pb ?: continue
                    }
                    out[r * eqW + col] = color
                    rowFilled[r] = true
                }
            }
        }
        current = next
    }
    // Claude: a full-size frame is ~48 MB; let it go before the flat fill and the eye images need the memory
    current = null

    // Each eye as a full sphere: the flat fill where there is one, the stereo band over it fading out toward its edges
    // Claude: the flat fill doesn't depend on the eye angle, so slider moves reuse the last preview's
    val cached = previewFlatFill?.takeIf { isPreview && it.first == dir }
    val flat = if (cached != null) cached.second
        else stitchFlatFill(dir, raw, unwrapped.map { it.yaw }, fovDeg, sampleSize, isPreview, job).also { if (isPreview) previewFlatFill = dir to it }
    val latFull = Math.toDegrees(atan(maxOf(cx, cy) / f)) - maxPitch - 2
    fun eyeSphere(band: IntArray): IntArray {
        val full = flat?.pixels?.copyOf() ?: IntArray(eqW * eqH) { Color.BLACK }
        for (r in 0 until bandH) {
            val lat = 90 - (bandTop + r).toDouble() / eqH * 180
            val weight = if (flat == null) 1.0 else ((latFull + 8 - abs(lat)) / 8).coerceIn(0.0, 1.0)
            if (weight == 0.0) continue
            for (c in 0 until eqW) {
                val stereo = band[r * eqW + c]
                if (stereo == 0) continue
                val i = (bandTop + r) * eqW + c
                // Claude: pure black is where the flat stitch had no frame; fading into it would darken the band edge
                full[i] = if (weight == 1.0 || full[i] == Color.BLACK) stereo else lerpColor(full[i], stereo, weight)
            }
        }
        return full
    }
    val rowFilledFull = BooleanArray(eqH) { row ->
        val r = row - bandTop
        (r in 0 until bandH && rowFilled[r]) || (flat != null && row in flat.coveredTop..flat.coveredBottom)
    }

    // Crop both eyes to the same rows so the viewer can overlay them
    val top = rowFilledFull.indexOfFirst { it }; val bottom = rowFilledFull.indexOfLast { it }
    if (top < 0) return null
    val croppedH = bottom - top + 1
    val timestamp = System.currentTimeMillis()
    val quality = if (isPreview) 85 else 95
    val source = shots.first().file.path
    val heading = raw[0][1].toFloat()
    fun eyeJpeg(out: IntArray): ByteArray {
        val bmp = Bitmap.createBitmap(out, top * eqW, eqW, eqW, croppedH, Bitmap.Config.ARGB_8888)
        val jpeg = ByteArrayOutputStream().use { bmp.compress(Bitmap.CompressFormat.JPEG, quality, it); it.toByteArray() }
        bmp.recycle()
        return withPhotoSphereXmp(jpeg, eqW, eqH, top, croppedH, heading)
    }
    // Left eye on top, full 2:1 equirect per eye; the _TB_360 suffix is how VR players spot the layout
    val tb = if (isPreview) null else Bitmap.createBitmap(eqW, eqH * 2, Bitmap.Config.ARGB_8888)
    // Claude: one eye at a time, since two full-size eye spheres at once are ~70 MB
    val leftPath = eyeSphere(outputs[0]).let { eye ->
        tb?.setPixels(eye, 0, eqW, 0, 0, eqW, eqH)
        saveOutputImage(eyeJpeg(eye), "PANO3D_$timestamp.jpg", isPreview, source)
    }
    val rightPath = rightEyePath(leftPath)!!
    eyeSphere(outputs[1]).let { eye ->
        tb?.setPixels(eye, 0, eqW, 0, eqH, eqW, eqH)
        File(rightPath).writeBytes(eyeJpeg(eye))
    }

    if (tb != null) {
        val file = File(AndroidAppContext.applicationCtx.cacheDir, "PANO3D_${timestamp}_TB_360.jpg")
        FileOutputStream(file).use { tb.compress(Bitmap.CompressFormat.JPEG, 92, it) }
        tb.recycle()
        copyPhotoInfo(source, file)
        publishJpeg(file, "Prescent/PhotoSphere3D", source)
        file.delete()
    }
    Log.d("Sphere3d", "Stereo sphere complete: $leftPath")
    return Sphere3dResult(leftPath, rightPath)
}

private class FlatSphere(val pixels: IntArray, val coveredTop: Int, val coveredBottom: Int)

/** The flat fill of the last previewed capture folder; one preview-size sphere is ~8 MB. */
@Volatile
private var previewFlatFill: Pair<File, FlatSphere?>? = null

/**
 * Returns a flat (mono) sphere from the ceiling and floor frames in fill.txt plus a ring of spin frames that ties
 * them to the horizon, or `null` when there are no fill frames or the stitch fails.
 *
 * The first spin frame goes first so the stitch shares the stereo band's heading reference.
 */
private fun stitchFlatFill(
    dir: File, spin: List<List<String>>, spinYaw: List<Double>, fovDeg: Double, sampleSize: Int, isPreview: Boolean, job: Job
): FlatSphere? {
    val fillFile = File(dir, "fill.txt")
    if (!fillFile.exists()) return null
    val fill = fillFile.readLines().filter { it.isNotBlank() }.map { it.split(" ") }
    if (fill.isEmpty()) return null

    val ring = mutableListOf(0)
    for (i in spin.indices) {
        if (abs(spinYaw[i] - spinYaw[ring.last()]) >= 20 && abs(spinYaw[i]) < 350) ring.add(i)
    }
    val entries = ring.map { spin[it] } + fill
    val orientations = entries.map { SphereOrientation(it[1].toFloat(), it[2].toFloat(), it[3].toFloat()) }
    fun loadFrame(k: Int): Mat {
        val bmp = decodeSharp(File(dir, entries[k][0]).path, sampleSize, sharpen = !isPreview)
            ?: error("Can't decode ${entries[k][0]}")
        val rgba = Mat(); Utils.bitmapToMat(bmp, rgba); bmp.recycle()
        val rgb = Mat(); Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_BGRA2BGR); rgba.release()
        return rgb
    }
    Log.d("Sphere3d", "Flat fill: ${ring.size} horizon + ${fill.size} ceiling/floor frames")
    val stitched = stitchEquirect(
        entries.size, ::loadFrame, orientations, entries.map { ExifInterface.ORIENTATION_NORMAL }, fovDeg, isPreview, parallaxCorrection = false, job
    ) ?: return null
    val w = stitched.rgba.cols(); val h = stitched.rgba.rows()
    val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
    Utils.matToBitmap(stitched.rgba, bmp)
    stitched.rgba.release()
    val pixels = IntArray(w * h)
    bmp.getPixels(pixels, 0, w, 0, 0, w, h)
    bmp.recycle()
    return FlatSphere(pixels, stitched.coveredTop, stitched.coveredBottom)
}

private fun lerpColor(a: Int, b: Int, t: Double): Int {
    fun ch(shift: Int) = (((a shr shift) and 0xFF) * (1 - t) + ((b shr shift) and 0xFF) * t).toInt()
    return (0xFF shl 24) or (ch(16) shl 16) or (ch(8) shl 8) or ch(0)
}

/**
 * Decodes the frame at [path] at 1/[sampleSize] size, with the blur from turning the phone undone first when
 * [sharpen] is set and its gyroscope trace shows it smeared, or returns `null` when it can't be decoded.
 *
 * Claude: only the final render sharpens; it costs ~0.1 s per frame and a turn has hundreds of frames
 */
private fun decodeSharp(path: String, sampleSize: Int, sharpen: Boolean): android.graphics.Bitmap? {
    val bmp = BitmapFactory.decodeFile(path, BitmapFactory.Options().apply { inSampleSize = sampleSize; inMutable = true }) ?: return null
    val trace = gyroTraceFor(path)
    if (!sharpen || !trace.exists()) return bmp
    val rgba = Mat(); Utils.bitmapToMat(bmp, rgba)
    val rgb = Mat(); Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB); rgba.release()
    val sharp = deblurByGyro(rgb, trace)
    rgb.release()
    if (sharp == null) return bmp
    Imgproc.cvtColor(sharp, sharp, Imgproc.COLOR_RGB2RGBA)
    Utils.matToBitmap(sharp, bmp)
    sharp.release()
    return bmp
}
