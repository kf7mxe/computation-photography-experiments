package com.kf7mxe.prescent.views

import android.content.ContentValues
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.ExifInterface
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import com.lightningkite.kiteui.views.AndroidAppContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.job
import kotlin.coroutines.coroutineContext
import org.opencv.android.Utils
import org.opencv.calib3d.Calib3d
import org.opencv.core.*
import org.opencv.features2d.ORB
import org.opencv.features2d.DescriptorMatcher
import org.opencv.imgproc.Imgproc
import org.opencv.video.DISOpticalFlow
import java.io.File
import java.io.FileOutputStream
import java.io.ByteArrayOutputStream
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.exp
import kotlin.math.sin
import kotlin.math.tan
import kotlin.math.abs
import kotlin.math.atan
import kotlin.math.atan2
import kotlin.math.asin
import kotlin.math.sqrt

actual suspend fun processPhotoSphere(
    images: List<String>,
    orientations: List<SphereOrientation>,
    maxPreviewSize: Int,
    parallaxCorrection: Boolean
): String? = withContext(Dispatchers.IO) {
    val context = AndroidAppContext.applicationCtx
    val isPreview = maxPreviewSize > 0
    Log.d("PhotoSphere", "Processing ${images.size} images, orientations: ${orientations.size}, parallax correction: $parallaxCorrection")
    val job = coroutineContext.job

    if (images.size < 2) return@withContext null

    try {
        fun loadMat(path: String): Mat? {
            val opts = BitmapFactory.Options()
            if (isPreview) {
                opts.inJustDecodeBounds = true
                BitmapFactory.decodeFile(path, opts)
                val w = opts.outWidth; val h = opts.outHeight
                var s = 1; while (w / s > maxPreviewSize || h / s > maxPreviewSize) s *= 2
                opts.inSampleSize = s; opts.inJustDecodeBounds = false
            }
            val bitmap = BitmapFactory.decodeFile(path, opts) ?: return null
            val rgba = Mat(); Utils.bitmapToMat(bitmap, rgba); bitmap.recycle()
            val rgb = Mat(); Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_BGRA2BGR); rgba.release()
            return rgb
        }

        val exifRotations = images.map { path ->
            try {
                val exif = ExifInterface(path)
                exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
            } catch (_: Exception) { ExifInterface.ORIENTATION_NORMAL }
        }

        // Claude: keep orientations/EXIF aligned with the frames that can be decoded; only the header is read here
        val good = images.indices.filter { i ->
            BitmapFactory.Options().apply { inJustDecodeBounds = true }.also { BitmapFactory.decodeFile(images[i], it) }.outWidth > 0
        }
        if (good.size < 2) return@withContext null

        val useOrientations = orientations.size >= images.size

        // Claude: a wrong focal length leaves gaps or overlaps between frames; the lens data is reliable, the alignment refines it
        val focal35 = try {
            ExifInterface(images[good.first()]).getAttributeInt(ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, 0)
        } catch (_: Exception) { 0 }
        val fovDeg = when {
            focal35 > 0 -> Math.toDegrees(2.0 * atan(18.0 / focal35)).takeIf { it in 30.0..120.0 } ?: 70.0
            else -> 70.0
        }

        if (useOrientations) {
            // Claude: frames are decoded when a step needs them and released right after, so memory doesn't grow with the frame count
            processSphereOrientations(
                good.size,
                // Claude: the stitch isn't a coroutine; checking here stops a cancelled run at its next frame instead of minutes later
                { k -> job.ensureActive(); loadMat(images[good[k]]) ?: error("Frame ${images[good[k]]} stopped decoding") },
                good.map { orientations[it] },
                good.map { exifRotations[it] },
                fovDeg,
                isPreview,
                parallaxCorrection
            )
        } else {
            val mats = good.mapNotNull { loadMat(images[it]) }
            try { processHomographyFallback(mats, isPreview) } finally { mats.forEach { it.release() } }
        }
    } catch (e: CancellationException) {
        throw e
    } catch (e: Exception) {
        Log.e("PhotoSphere", "Processing failed", e)
        null
    }
}

private fun processSphereOrientations(
    frameCount: Int,
    loadFrame: (Int) -> Mat,
    orientations: List<SphereOrientation>,
    exifRotations: List<Int>,
    hfovDeg: Double,
    isPreview: Boolean,
    parallaxCorrection: Boolean
): String? {
    Log.d("PhotoSphere", "Using gyroscope orientations for spherical projection")
    val stitched = stitchEquirect(frameCount, loadFrame, orientations, exifRotations, hfovDeg, isPreview, parallaxCorrection) ?: return null
    val eqW = stitched.rgba.cols(); val eqH = stitched.rgba.rows()

    // Claude: drop the empty rows above/below the covered band; the XMP below tells viewers where it sits
    val coveredH = stitched.coveredBottom - stitched.coveredTop + 1
    val band = Mat(stitched.rgba, Rect(0, stitched.coveredTop, eqW, coveredH)).clone()
    stitched.rgba.release()
    val bitmap = Bitmap.createBitmap(eqW, coveredH, Bitmap.Config.ARGB_8888)
    Utils.matToBitmap(band, bitmap)
    band.release()

    val jpeg = ByteArrayOutputStream().use { out ->
        bitmap.compress(Bitmap.CompressFormat.JPEG, if (isPreview) 85 else 95, out)
        out.toByteArray()
    }
    bitmap.recycle()
    // Claude: the metadata must be in the bytes before they reach the gallery; Google Photos and the in-app
    // viewer both rely on it to treat the file as a sphere and place the cropped band.
    val withXmp = withPhotoSphereXmp(jpeg, eqW, eqH, stitched.coveredTop, coveredH, orientations.firstOrNull()?.azimuth ?: 0f)
    // "PANO_" is the prefix Google's own camera uses for panoramas
    val savedPath = saveOutputImage(withXmp, "PANO_${System.currentTimeMillis()}.jpg", isPreview)

    Log.d("PhotoSphere", "Equirectangular complete: $savedPath")
    return savedPath
}

/** A full equirectangular RGBA image, black outside rows [coveredTop]..[coveredBottom] and wherever no frame reached. */
internal class StitchedSphere(val rgba: Mat, val coveredTop: Int, val coveredBottom: Int)

/**
 * Returns [frameCount] frames stitched into a 2:1 equirectangular sphere, 2048 wide for a preview and 4096 otherwise,
 * or `null` when no frame lands in it.
 *
 * [loadFrame] decodes frame `i` as a 3-channel Mat; it is called more than once per frame and every Mat it
 * returns is released here, so only one frame is in memory at a time.
 *
 * Headings are relative to the first frame, which keeps its gyro rotation; the others are refined from their overlaps.
 */
internal fun stitchEquirect(
    frameCount: Int,
    loadFrame: (Int) -> Mat,
    orientations: List<SphereOrientation>,
    exifRotations: List<Int>,
    hfovDeg: Double,
    isPreview: Boolean,
    parallaxCorrection: Boolean
): StitchedSphere? {

    val first = loadFrame(0)
    val imW = first.cols(); val imH = first.rows()
    first.release()

    // Determine sensor-native dimensions from the first image's EXIF rotation
    val firstRot = exifRotations.getOrElse(0) { ExifInterface.ORIENTATION_NORMAL }
    val sensorW: Int; val sensorH: Int
    when (firstRot) {
        ExifInterface.ORIENTATION_ROTATE_90, ExifInterface.ORIENTATION_ROTATE_270 -> {
            sensorW = imH; sensorH = imW
        }
        else -> {
            sensorW = imW; sensorH = imH
        }
    }

    // Estimate camera intrinsics using the sensor's native dimensions
    val sensorLongPx = maxOf(sensorW, sensorH)
    val nominalF = (sensorLongPx / 2.0) / tan(Math.toRadians(hfovDeg / 2.0))
    val cx_s = sensorW / 2.0
    val cy_s = sensorH / 2.0

    Log.d("PhotoSphere", "Sensor: ${sensorW}x$sensorH, image: ${imW}x$imH, first EXIF: $firstRot")

    // Equirectangular output (2:1); both sides must divide by 2^levels for the blending pyramid
    val eqW = if (isPreview) 2048 else 4096; val eqH = eqW / 2
    val levels = 5
    val block = 1 shl levels

    // Claude: pixel (row, col) looks along (sinLon·cosLat, sinLat, cosLon·cosLat); x=east, z=north so the panorama isn't mirrored
    val cosLat = FloatArray(eqH); val sinLat = FloatArray(eqH)
    for (row in 0 until eqH) {
        val lat = Math.PI / 2.0 - (row.toDouble() / eqH) * Math.PI
        cosLat[row] = cos(lat).toFloat(); sinLat[row] = sin(lat).toFloat()
    }
    val sinLon = FloatArray(eqW); val cosLon = FloatArray(eqW)
    for (col in 0 until eqW) {
        val lon = (col.toDouble() / eqW) * 2.0 * Math.PI - Math.PI
        sinLon[col] = sin(lon).toFloat(); cosLon[col] = cos(lon).toFloat()
    }

    val refAz = orientations[0].azimuth
    val gyroAxes = orientations.map { cameraAxes(it.azimuth - refAz, it.pitch, it.roll) }
    // Claude: the alignment's feature pass decodes every frame anyway, so the seam finder's thumbnails are made then
    val thumbs = arrayOfNulls<Thumb>(frameCount)
    val loadAndThumb = { i: Int -> loadFrame(i).also { if (thumbs[i] == null) thumbs[i] = makeThumb(it) } }
    val (axes, f, gains) = refineAlignment(frameCount, loadAndThumb, gyroAxes, exifRotations, sensorW, sensorH, nominalF, hfovDeg)
    val thumbList = (0 until frameCount).map { i -> thumbs[i] ?: loadFrame(i).let { m -> makeThumb(m).also { m.release() } } }

    val seamStart = System.currentTimeMillis()
    // Claude: fixed size; a 1024-wide grid took ~23 s on a Pixel 6 for no visible gain, the blend hides the 8 px steps
    val gridW = 512; val gridH = gridW / 2
    val seams = findSeams(SphereGrid(gridW, axes, f, sensorW, sensorH, exifRotations, gains, thumbList))
    Log.d("PhotoSphere", "Seams: ${System.currentTimeMillis() - seamStart} ms")
    // Claude: finer than the seam grid, since the offsets it measures are only a few cells at this size
    val shiftGridW = 1024
    val shifts = if (parallaxCorrection) {
        val parallaxStart = System.currentTimeMillis()
        findParallaxShifts(SphereGrid(shiftGridW, axes, f, sensorW, sensorH, exifRotations, gains, thumbList), seams, gridW)
            .also { Log.d("PhotoSphere", "Parallax: ${System.currentTimeMillis() - parallaxStart} ms") }
    } else List<ParallaxShift?>(frameCount) { null }

    // Pass 1: every output pixel comes from a single frame. Averaging overlapping frames turns any misalignment
    // (parallax, people moving) into a see-through ghost; one frame per pixel leaves a seam instead, which the
    // multi-band blend below hides. The seam finder picks the frame; where its low-resolution choice doesn't reach
    // a pixel, the frame the pixel is most central in is used.
    val label = run {
        val label = ByteArray(eqH * eqW) { -1 }
        val best = FloatArray(eqH * eqW)
        val fromSeams = BooleanArray(eqH * eqW)
        for (i in 0 until frameCount) {
            val m = axes[i]
            for (row in 0 until eqH) {
                val cl = cosLat[row]; val py = sinLat[row]
                val seamRow = row * gridH / eqH * gridW
                for (col in 0 until eqW) {
                    val px = sinLon[col] * cl; val pz = cosLon[col] * cl
                    val camZ = px * m[6] + py * m[7] + pz * m[8]
                    if (camZ <= 0.001) continue
                    val u = f * (px * m[0] + py * m[1] + pz * m[2]) / camZ + cx_s
                    val v = f * (px * m[3] + py * m[4] + pz * m[5]) / camZ + cy_s
                    if (u < 0 || u >= sensorW - 1 || v < 0 || v >= sensorH - 1) continue
                    val w = ((1.0 - abs(u - cx_s) / cx_s) * (1.0 - abs(v - cy_s) / cy_s)).toFloat()
                    val k = row * eqW + col
                    if (seams[seamRow + col * gridW / eqW] == i) { label[k] = i.toByte(); fromSeams[k] = true }
                    else if (!fromSeams[k] && w > best[k]) { best[k] = w; label[k] = i.toByte() }
                }
            }
        }
        label
    }

    // Bounding box of each frame's pixels, so pass 2 only works where the frame is used.
    val minRow = IntArray(frameCount) { eqH }; val maxRow = IntArray(frameCount) { -1 }
    val minCol = IntArray(frameCount) { eqW }; val maxCol = IntArray(frameCount) { -1 }
    for (row in 0 until eqH) for (col in 0 until eqW) {
        val l = label[row * eqW + col].toInt()
        if (l < 0) continue
        if (row < minRow[l]) minRow[l] = row
        if (row > maxRow[l]) maxRow[l] = row
        if (col < minCol[l]) minCol[l] = col
        if (col > maxCol[l]) maxCol[l] = col
    }

    // Pass 2: multi-band blend (Burt & Adelson). Fine detail switches sharply at the seam, broad brightness and
    // colour blend over a wide band, so seams don't show as edges or exposure steps.
    val lapAcc = (0..levels).map { Mat(eqH shr it, eqW shr it, CvType.CV_32FC3, Scalar(0.0, 0.0, 0.0)) }
    val maskAcc = (0..levels).map { Mat(eqH shr it, eqW shr it, CvType.CV_32F, Scalar(0.0)) }
    val margin = block * 4
    for (i in 0 until frameCount) {
        if (maxRow[i] < 0) { shifts[i]?.shift?.release(); continue }
        val x0 = (minCol[i] - margin).coerceAtLeast(0) / block * block
        val y0 = (minRow[i] - margin).coerceAtLeast(0) / block * block
        val x1 = minOf(eqW, (maxCol[i] + 1 + margin + block - 1) / block * block)
        val y1 = minOf(eqH, (maxRow[i] + 1 + margin + block - 1) / block * block)
        val w = x1 - x0; val h = y1 - y0
        val mapXData = FloatArray(w * h); val mapYData = FloatArray(w * h); val maskData = FloatArray(w * h)
        val exifRot = exifRotations.getOrElse(i) { ExifInterface.ORIENTATION_NORMAL }
        val m = axes[i]
        var pIdx = 0
        for (row in y0 until y1) {
            val cl = cosLat[row]; val py = sinLat[row]
            for (col in x0 until x1) {
                val px = sinLon[col] * cl; val pz = cosLon[col] * cl
                val camZ = px * m[6] + py * m[7] + pz * m[8]
                if (camZ > 0.001) {
                    val sensorU = f * (px * m[0] + py * m[1] + pz * m[2]) / camZ + cx_s
                    val sensorV = f * (px * m[3] + py * m[4] + pz * m[5]) / camZ + cy_s
                    val imgU: Double; val imgV: Double
                    when (exifRot) {
                        ExifInterface.ORIENTATION_ROTATE_90 -> { imgU = sensorV; imgV = sensorW - sensorU }
                        ExifInterface.ORIENTATION_ROTATE_180 -> { imgU = sensorW - sensorU; imgV = sensorH - sensorV }
                        ExifInterface.ORIENTATION_ROTATE_270 -> { imgU = sensorH - sensorV; imgV = sensorU }
                        else -> { imgU = sensorU; imgV = sensorV }
                    }
                    // Claude: clamped, so outside the frame the edge colour repeats instead of black bleeding into the blend
                    mapXData[pIdx] = imgU.coerceIn(0.0, imW - 1.0).toFloat()
                    mapYData[pIdx] = imgV.coerceIn(0.0, imH - 1.0).toFloat()
                } else {
                    mapXData[pIdx] = -1f; mapYData[pIdx] = -1f
                }
                maskData[pIdx] = if (label[row * eqW + col].toInt() == i) 1f else 0f
                pIdx++
            }
        }
        var mapX = Mat(h, w, CvType.CV_32F).apply { put(0, 0, mapXData) }
        var mapY = Mat(h, w, CvType.CV_32F).apply { put(0, 0, mapYData) }
        val parallax = shifts[i]
        if (parallax != null) {
            // Sample the maps themselves at p + shift, so the frame is still interpolated only once
            val s = eqW / shiftGridW
            val big = Mat()
            Imgproc.resize(parallax.shift, big, Size(parallax.rect.width * s.toDouble(), parallax.rect.height * s.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            val bw = big.cols(); val bh = big.rows()
            val b = FloatArray(bw * bh * 2); big.get(0, 0, b); big.release()
            val bx0 = parallax.rect.x * s; val by0 = parallax.rect.y * s
            val gx = FloatArray(w * h); val gy = FloatArray(w * h)
            var q = 0
            for (row in y0 until y1) for (col in x0 until x1) {
                val bx = col - bx0; val by = row - by0
                val inside = bx in 0 until bw && by in 0 until bh
                gx[q] = (col - x0) + if (inside) b[(by * bw + bx) * 2] * s else 0f
                gy[q] = (row - y0) + if (inside) b[(by * bw + bx) * 2 + 1] * s else 0f
                q++
            }
            val gxMat = Mat(h, w, CvType.CV_32F).apply { put(0, 0, gx) }
            val gyMat = Mat(h, w, CvType.CV_32F).apply { put(0, 0, gy) }
            val shiftedX = Mat(); val shiftedY = Mat()
            Imgproc.remap(mapX, shiftedX, gxMat, gyMat, Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE)
            Imgproc.remap(mapY, shiftedY, gxMat, gyMat, Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE)
            gxMat.release(); gyMat.release(); mapX.release(); mapY.release()
            mapX = shiftedX; mapY = shiftedY
            parallax.shift.release()
        }
        var mask = Mat(h, w, CvType.CV_32F).apply { put(0, 0, maskData) }
        val warped = Mat()
        val frame = loadFrame(i)
        Imgproc.remap(frame, warped, mapX, mapY, Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE)
        frame.release()
        mapX.release(); mapY.release()
        var gauss = Mat()
        warped.convertTo(gauss, CvType.CV_32FC3, gains[i])
        warped.release()

        for (k in 0..levels) {
            val band: Mat
            if (k < levels) {
                val down = Mat(); Imgproc.pyrDown(gauss, down)
                band = Mat(); Imgproc.pyrUp(down, band, gauss.size())
                Core.subtract(gauss, band, band)
                gauss.release(); gauss = down
            } else {
                band = gauss
            }
            val mask3 = Mat(); Imgproc.cvtColor(mask, mask3, Imgproc.COLOR_GRAY2RGB)
            Core.multiply(band, mask3, band)
            mask3.release()
            val ky0 = y0 shr k; val ky1 = y1 shr k; val kx0 = x0 shr k; val kx1 = x1 shr k
            val accRoi = lapAcc[k].submat(ky0, ky1, kx0, kx1)
            val maskRoi = maskAcc[k].submat(ky0, ky1, kx0, kx1)
            Core.add(accRoi, band, accRoi)
            Core.add(maskRoi, mask, maskRoi)
            accRoi.release(); maskRoi.release(); band.release()
            if (k < levels) {
                val maskDown = Mat(); Imgproc.pyrDown(mask, maskDown)
                mask.release(); mask = maskDown
            }
        }
        mask.release()
    }

    // Collapse the pyramid, normalising each level by how much mask reached it.
    var result = Mat()
    for (k in levels downTo 0) {
        val weight = Mat(); Core.max(maskAcc[k], Scalar(1e-6), weight)
        val weight3 = Mat(); Imgproc.cvtColor(weight, weight3, Imgproc.COLOR_GRAY2RGB)
        val level = Mat(); Core.divide(lapAcc[k], weight3, level)
        weight.release(); weight3.release()
        if (k < levels) {
            val up = Mat(); Imgproc.pyrUp(result, up, level.size())
            Core.add(level, up, level)
            up.release()
        }
        result.release(); result = level
    }
    lapAcc.forEach { it.release() }

    // Every labelled pixel has mask 1 at full resolution; anything else had no frame.
    val covered = Mat()
    Core.compare(maskAcc[0], Scalar(0.5), covered, Core.CMP_GT)
    maskAcc.forEach { it.release() }
    val uncovered = Mat(); Core.bitwise_not(covered, uncovered)
    result.setTo(Scalar(0.0, 0.0, 0.0), uncovered)
    uncovered.release()
    val rowCover = Mat()
    Core.reduce(covered, rowCover, 1, Core.REDUCE_MAX, CvType.CV_8U)
    val rowBytes = ByteArray(eqH)
    rowCover.get(0, 0, rowBytes)
    rowCover.release(); covered.release()
    val coveredTop = rowBytes.indexOfFirst { it.toInt() != 0 }
    val coveredBottom = rowBytes.indexOfLast { it.toInt() != 0 }
    if (coveredTop < 0) { result.release(); return null }

    // Convert to RGBA for bitmap output
    val rgbResult = Mat(eqH, eqW, CvType.CV_8UC3)
    result.convertTo(rgbResult, CvType.CV_8UC3, 1.0)
    val rgbaResult = Mat()
    Imgproc.cvtColor(rgbResult, rgbaResult, Imgproc.COLOR_RGB2RGBA)
    rgbResult.release(); result.release()
    return StitchedSphere(rgbaResult, coveredTop, coveredBottom)
}

/**
 * Returns the camera rotation for a gyro reading as 9 values, rows right, down and forward,
 * each a world (east, up, north) vector. [roll] turns right/down about the forward axis.
 */
internal fun cameraAxes(azimuth: Float, pitch: Float, roll: Float): DoubleArray {
    val t = Math.toRadians(azimuth.toDouble()); val p = Math.toRadians(pitch.toDouble()); val r = Math.toRadians(roll.toDouble())
    val right0 = doubleArrayOf(cos(t), 0.0, -sin(t))
    val down0 = doubleArrayOf(sin(p) * sin(t), -cos(p), sin(p) * cos(t))
    val forward = doubleArrayOf(sin(t) * cos(p), sin(p), cos(t) * cos(p))
    return DoubleArray(9).also { m ->
        for (k in 0..2) {
            m[k] = cos(r) * right0[k] - sin(r) * down0[k]
            m[3 + k] = cos(r) * down0[k] + sin(r) * right0[k]
            m[6 + k] = forward[k]
        }
    }
}

private class FeatureMatch(
    val i: Int, val j: Int,
    val pointsI: List<Point>, val pointsJ: List<Point>,
    /** Local brightness (0..255) around each matched point, used to balance exposure between frames. */
    val lumI: List<Double>, val lumJ: List<Double>
) {
    fun subset(keep: List<Int>) =
        FeatureMatch(i, j, keep.map { pointsI[it] }, keep.map { pointsJ[it] }, keep.map { lumI[it] }, keep.map { lumJ[it] })
}

private data class Alignment(val axes: List<DoubleArray>, val focal: Double, val gains: List<Double>)

/** Returns the unit camera-space ray through sensor pixel [p] for focal length [f] and principal point ([cx], [cy]). */
private fun cameraRay(p: Point, f: Double, cx: Double, cy: Double): DoubleArray {
    val x = (p.x - cx) / f; val y = (p.y - cy) / f
    val n = sqrt(x * x + y * y + 1.0)
    return doubleArrayOf(x / n, y / n, 1.0 / n)
}

/** Returns the world direction of camera-space ray [c] under rotation [m] (rows right, down, forward), that is mᵀc. */
private fun toWorld(m: DoubleArray, c: DoubleArray) = DoubleArray(3) { k -> m[k] * c[0] + m[3 + k] * c[1] + m[6 + k] * c[2] }

private fun angleDeg(a: DoubleArray, b: DoubleArray) =
    Math.toDegrees(kotlin.math.acos((a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).coerceIn(-1.0, 1.0)))

/** A frame shrunk for seam finding: packed 3-byte pixels, [scale] times the size of the full frame. */
private class Thumb(val rgb: ByteArray, val width: Int, val height: Int, val scale: Double)

private fun makeThumb(frame: Mat): Thumb {
    val small = Mat()
    val scale = minOf(1.0, 400.0 / maxOf(frame.cols(), frame.rows()))
    Imgproc.resize(frame, small, Size(), scale, scale, Imgproc.INTER_AREA)
    val rgb = ByteArray(small.cols() * small.rows() * 3)
    small.get(0, 0, rgb)
    return Thumb(rgb, small.cols(), small.rows(), small.cols().toDouble() / frame.cols()).also { small.release() }
}

/** A low-resolution equirectangular grid of [width]×[width]/2 cells that the aligned frames' thumbnails are projected onto. */
private class SphereGrid(
    val width: Int,
    private val axes: List<DoubleArray>,
    private val f: Double,
    private val sensorW: Int,
    private val sensorH: Int,
    private val exifRotations: List<Int>,
    private val gains: List<Double>,
    private val thumbs: List<Thumb>
) {
    val height = width / 2
    val n = width * height
    val frameCount get() = thumbs.size
    private val dir = FloatArray(n * 3).also { dir ->
        for (r in 0 until height) {
            val lat = Math.PI / 2 - (r + 0.5) / height * Math.PI
            for (c in 0 until width) {
                val lon = (c + 0.5) / width * 2 * Math.PI - Math.PI
                val k = (r * width + c) * 3
                dir[k] = (sin(lon) * cos(lat)).toFloat(); dir[k + 1] = sin(lat).toFloat(); dir[k + 2] = (cos(lon) * cos(lat)).toFloat()
            }
        }
    }

    /** Fills [cen] with frame [i]'s centrality per cell (0 where it doesn't reach) and [rgb] with its colour there. */
    fun project(i: Int, cen: FloatArray, rgb: ByteArray) {
        val cx = sensorW / 2.0; val cy = sensorH / 2.0
        // Claude: cells near a frame's edge are left to other frames, so the full-resolution pass never samples past the edge
        val edge = 0.03 * maxOf(sensorW, sensorH)
        val m = axes[i]; val t = thumbs[i]; val gain = gains[i]
        for (k in 0 until n) {
            cen[k] = 0f
            val px = dir[k * 3]; val py = dir[k * 3 + 1]; val pz = dir[k * 3 + 2]
            val z = px * m[6] + py * m[7] + pz * m[8]
            if (z <= 0.001) continue
            val u = f * (px * m[0] + py * m[1] + pz * m[2]) / z + cx
            val v = f * (px * m[3] + py * m[4] + pz * m[5]) / z + cy
            if (u < edge || u >= sensorW - edge || v < edge || v >= sensorH - edge) continue
            val imgU: Double; val imgV: Double
            when (exifRotations.getOrElse(i) { ExifInterface.ORIENTATION_NORMAL }) {
                ExifInterface.ORIENTATION_ROTATE_90 -> { imgU = v; imgV = sensorW - u }
                ExifInterface.ORIENTATION_ROTATE_180 -> { imgU = sensorW - u; imgV = sensorH - v }
                ExifInterface.ORIENTATION_ROTATE_270 -> { imgU = sensorH - v; imgV = u }
                else -> { imgU = u; imgV = v }
            }
            val tx = (imgU * t.scale).toInt().coerceIn(0, t.width - 1)
            val ty = (imgV * t.scale).toInt().coerceIn(0, t.height - 1)
            val src = (ty * t.width + tx) * 3
            for (ch in 0..2) rgb[k * 3 + ch] = ((t.rgb[src + ch].toInt() and 0xFF) * gain).toInt().coerceIn(0, 255).toByte()
            cen[k] = ((1.0 - abs(u - cx) / cx) * (1.0 - abs(v - cy) / cy)).toFloat()
        }
    }
}

/**
 * Returns which frame each cell of [grid] should come from, or -1 where no frame reaches it.
 *
 * Starts from the frame each cell is most central in, then for each frame in turn finds the minimum graph cut
 * that decides which cells switch to it. A cut through cells where the two frames' colours differ (parallax,
 * moving people, misalignment) is expensive, so seams settle where the overlapping frames agree.
 */
private fun findSeams(grid: SphereGrid): IntArray {
    val gridW = grid.width; val gridH = grid.height; val n = grid.n
    val label = IntArray(n) { -1 }
    val curCen = FloatArray(n); val curRgb = ByteArray(n * 3)
    val cen = FloatArray(n); val rgb = ByteArray(n * 3)
    for (i in 0 until grid.frameCount) {
        grid.project(i, cen, rgb)
        for (k in 0 until n) if (cen[k] > curCen[k]) {
            curCen[k] = cen[k]; label[k] = i
            System.arraycopy(rgb, k * 3, curRgb, k * 3, 3)
        }
    }

    // Claude: costs are in summed 0..255 channel differences; centralityWeight keeps seams away from frame edges
    // unless that avoids a visible mismatch, seamLength makes shorter seams win among equally good ones
    val centralityWeight = 30f; val seamLength = 8f; val forced = 1e9f
    val node = IntArray(n) { -1 }
    var changed = 0
    repeat(2) {
        for (i in 0 until grid.frameCount) {
            grid.project(i, cen, rgb)
            val cells = (0 until n).filter { cen[it] > 0f }
            if (cells.isEmpty()) continue
            cells.forEachIndexed { idx, k -> node[k] = idx }
            fun diff(k: Int): Float = if (label[k] < 0) 0f else
                (0..2).sumOf { ch -> abs((rgb[k * 3 + ch].toInt() and 0xFF) - (curRgb[k * 3 + ch].toInt() and 0xFF)) }.toFloat()
            val s = cells.size; val t = s + 1
            val flow = MaxFlow(cells.size + 2, cells.size * 8)
            for (k in cells) {
                val p = node[k]
                val r = k / gridW; val c = k % gridW
                val right = r * gridW + (c + 1) % gridW
                val left = r * gridW + (c + gridW - 1) % gridW
                val atEdge = node[right] < 0 || node[left] < 0 ||
                    (r > 0 && node[k - gridW] < 0) || (r < gridH - 1 && node[k + gridW] < 0)
                val switchCost = when {
                    label[k] == i -> 0f
                    // Claude: a cell bordering where frame i doesn't reach must keep its frame, or the seam would leave frame i's coverage
                    label[k] >= 0 && atEdge -> forced
                    else -> centralityWeight * (1f - cen[k])
                }
                // Claude: cells already on frame i stay on it; letting them "keep" would hide their existing seam from the cut
                val keepCost = if (label[k] < 0 || label[k] == i) forced else centralityWeight * (1f - curCen[k])
                flow.addEdge(s, p, keepCost, 0f)
                flow.addEdge(p, t, switchCost, 0f)
                // Right and down neighbours only, so each pair is added once
                for (q in if (r < gridH - 1) intArrayOf(right, k + gridW) else intArrayOf(right)) {
                    if (node[q] < 0) continue
                    val c = diff(k) + diff(q) + seamLength
                    flow.addEdge(p, node[q], c, c)
                }
            }
            flow.run(s, t)
            val switched = flow.sourceSide(s)
            for (k in cells) {
                if (switched[node[k]] && label[k] != i) {
                    label[k] = i; curCen[k] = cen[k]; changed++
                    System.arraycopy(rgb, k * 3, curRgb, k * 3, 3)
                }
                node[k] = -1
            }
        }
    }
    Log.d("PhotoSphere", "Seams: $changed cell moves on a ${gridW}x$gridH grid")
    return label
}

/** How far to move where a frame is sampled: a 2-channel float (dx, dy) Mat in grid cells, covering [rect] of the grid. */
private class ParallaxShift(val rect: Rect, val shift: Mat)

/**
 * Returns, per frame, how far to move where it is sampled so that near its seams it meets its neighbours halfway,
 * or `null` for a frame that covers too little of [grid] to measure.
 *
 * Parallax (the lens moving between shots) puts near objects in slightly different places in overlapping frames,
 * which no rotation can fix. Optical flow measures that offset against the frame across each seam ([seams], a
 * [seamW]-wide label grid); each frame takes half of it, fading to none deeper inside its own region, so both
 * sides of a seam meet in the middle while the rest of the frame stays untouched.
 */
private fun findParallaxShifts(grid: SphereGrid, seams: IntArray, seamW: Int): List<ParallaxShift?> {
    val w = grid.width; val h = grid.height; val n = grid.n
    val ratio = w / seamW
    val label = IntArray(n) { k -> seams[(k / w / ratio) * seamW + (k % w) / ratio] }
    val cen = FloatArray(n); val rgb = ByteArray(n * 3)
    fun gray(k: Int) = ((rgb[k * 3].toInt() and 0xFF) * 77 + (rgb[k * 3 + 1].toInt() and 0xFF) * 150 +
        (rgb[k * 3 + 2].toInt() and 0xFF) * 29) shr 8

    // Per cell: brightness of the frame the seams chose, and of the two frames the cell is most central in,
    // so each frame can be compared against "whatever is on the other side of its seam".
    val labelGray = IntArray(n) { -1 }
    val best1 = IntArray(n) { -1 }; val best2 = IntArray(n) { -1 }
    val cen1 = FloatArray(n); val cen2 = FloatArray(n)
    val gray1 = IntArray(n); val gray2 = IntArray(n)
    for (i in 0 until grid.frameCount) {
        grid.project(i, cen, rgb)
        for (k in 0 until n) {
            val c = cen[k]
            if (c <= 0f) continue
            val g = gray(k)
            if (label[k] == i) labelGray[k] = g
            if (c > cen1[k]) {
                cen2[k] = cen1[k]; best2[k] = best1[k]; gray2[k] = gray1[k]
                cen1[k] = c; best1[k] = i; gray1[k] = g
            } else if (c > cen2[k]) {
                cen2[k] = c; best2[k] = i; gray2[k] = g
            }
        }
    }

    val dis = DISOpticalFlow.create(DISOpticalFlow.PRESET_MEDIUM)
    // Claude: in grid cells; at 1024 wide the shift fades out over ~7° from the seam and is capped at ~1.5°
    val fade = w / 48f; val maxShift = w / 240f
    var shiftSum = 0.0; var shiftCount = 0
    val result = (0 until grid.frameCount).map { i ->
        grid.project(i, cen, rgb)
        var r0 = h; var r1 = -1; var c0 = w; var c1 = -1
        for (k in 0 until n) if (cen[k] > 0f) {
            val r = k / w; val c = k % w
            if (r < r0) r0 = r; if (r > r1) r1 = r
            if (c < c0) c0 = c; if (c > c1) c1 = c
        }
        val rw = c1 - c0 + 1; val rh = r1 - r0 + 1
        if (rw < 16 || rh < 16) return@map null
        val own = ByteArray(rw * rh); val other = ByteArray(rw * rh); val region = ByteArray(rw * rh)
        for (r in r0..r1) for (c in c0..c1) {
            val k = r * w + c; val q = (r - r0) * rw + (c - c0)
            if (cen[k] <= 0f) {
                // Claude: outside this frame both images show the neighbour, so the frame's own edge doesn't read as motion
                val o = if (labelGray[k] >= 0) labelGray[k] else if (best1[k] >= 0) gray1[k] else 0
                own[q] = o.toByte(); other[q] = o.toByte()
                continue
            }
            val g = gray(k)
            val otherFrame = if (best1[k] != i) gray1[k] else if (best2[k] >= 0) gray2[k] else g
            own[q] = g.toByte()
            other[q] = (if (label[k] != i && labelGray[k] >= 0) labelGray[k] else otherFrame).toByte()
            if (label[k] == i) region[q] = -1
        }
        val i0 = Mat(rh, rw, CvType.CV_8U).apply { put(0, 0, other) }
        val i1 = Mat(rh, rw, CvType.CV_8U).apply { put(0, 0, own) }
        val flow = Mat()
        // Claude: DIS gives own(p + flow) ≈ other(p), so sampling this frame at p + flow shows what its neighbour shows
        dis.calc(i0, i1, flow)
        Imgproc.GaussianBlur(flow, flow, Size(0.0, 0.0), 2.0)
        val fl = FloatArray(rw * rh * 2); flow.get(0, 0, fl)

        // Keep the flow only where it makes the two frames agree better: on blank walls and ceilings DIS invents
        // motion, which would bend them into waves.
        val sampleX = FloatArray(rw * rh) { q -> q % rw + fl[q * 2] }
        val sampleY = FloatArray(rw * rh) { q -> q / rw + fl[q * 2 + 1] }
        val sxMat = Mat(rh, rw, CvType.CV_32F).apply { put(0, 0, sampleX) }
        val syMat = Mat(rh, rw, CvType.CV_32F).apply { put(0, 0, sampleY) }
        val moved = Mat()
        Imgproc.remap(i1, moved, sxMat, syMat, Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE)
        fun blurredDiff(a: Mat, b: Mat): FloatArray {
            val diff = Mat(); Core.absdiff(a, b, diff)
            val diffF = Mat(); diff.convertTo(diffF, CvType.CV_32F); diff.release()
            Imgproc.GaussianBlur(diffF, diffF, Size(0.0, 0.0), 4.0)
            return FloatArray(rw * rh).also { diffF.get(0, 0, it); diffF.release() }
        }
        val errBefore = blurredDiff(i1, i0); val errAfter = blurredDiff(moved, i0)
        sxMat.release(); syMat.release(); moved.release()

        // Distance to the seam from both sides: inside this frame's region, and outside it where the frame still
        // feeds the blend's broad bands, so the shift is continuous across the seam.
        val regionMat = Mat(rh, rw, CvType.CV_8U).apply { put(0, 0, region) }
        val outsideMat = Mat(); Core.bitwise_not(regionMat, outsideMat)
        val distIn = Mat(); val distOut = Mat()
        Imgproc.distanceTransform(regionMat, distIn, Imgproc.DIST_L2, 3)
        Imgproc.distanceTransform(outsideMat, distOut, Imgproc.DIST_L2, 3)
        val dIn = FloatArray(rw * rh); distIn.get(0, 0, dIn)
        val dOut = FloatArray(rw * rh); distOut.get(0, 0, dOut)
        i0.release(); i1.release(); regionMat.release(); outsideMat.release(); distIn.release(); distOut.release()
        for (r in r0..r1) for (c in c0..c1) {
            val q = (r - r0) * rw + (c - c0)
            val seamDist = if (region[q] != 0.toByte()) dIn[q] else dOut[q]
            val confidence = ((errBefore[q] - errAfter[q]) / (errBefore[q] + 4f)).coerceIn(0f, 1f)
            // Half the offset, so the frame on the other side of the seam covers the other half
            val weight = if (cen[r * w + c] <= 0f) 0f else 0.5f * confidence * (1f - seamDist / fade).coerceIn(0f, 1f)
            var dx = fl[q * 2] * weight; var dy = fl[q * 2 + 1] * weight
            val len = sqrt(dx * dx + dy * dy)
            if (len > maxShift) { dx *= maxShift / len; dy *= maxShift / len }
            fl[q * 2] = dx; fl[q * 2 + 1] = dy
            if (weight > 0f) { shiftSum += sqrt(dx * dx + dy * dy); shiftCount++ }
        }
        flow.put(0, 0, fl)
        // Claude: the confidence gate switches on and off between neighbouring cells; smoothing keeps that from tearing
        Imgproc.GaussianBlur(flow, flow, Size(0.0, 0.0), 2.0)
        ParallaxShift(Rect(c0, r0, rw, rh), flow)
    }
    Log.d("PhotoSphere", "Parallax: mean shift ${"%.2f".format(shiftSum / maxOf(1, shiftCount) * 360.0 / w)}° over $shiftCount cells")
    return result
}

/** Dinic's maximum flow on a graph built with [addEdge]; an edge's reverse is the arc right after it. */
private class MaxFlow(private val nodes: Int, maxEdges: Int) {
    private val head = IntArray(nodes) { -1 }
    private val next = IntArray(maxEdges * 2)
    private val to = IntArray(maxEdges * 2)
    private val cap = FloatArray(maxEdges * 2)
    private var arcs = 0
    private val level = IntArray(nodes)

    fun addEdge(a: Int, b: Int, capAB: Float, capBA: Float) {
        arc(a, b, capAB); arc(b, a, capBA)
    }

    private fun arc(a: Int, b: Int, c: Float) {
        to[arcs] = b; cap[arcs] = c; next[arcs] = head[a]; head[a] = arcs++
    }

    private fun bfs(s: Int, t: Int): Boolean {
        level.fill(-1); level[s] = 0
        val queue = IntArray(nodes); var qh = 0; var qt = 0
        queue[qt++] = s
        while (qh < qt) {
            val u = queue[qh++]
            var e = head[u]
            while (e != -1) {
                if (cap[e] > EPS && level[to[e]] < 0) { level[to[e]] = level[u] + 1; queue[qt++] = to[e] }
                e = next[e]
            }
        }
        return level[t] >= 0
    }

    fun run(s: Int, t: Int) {
        val path = IntArray(nodes)
        while (bfs(s, t)) {
            val current = head.copyOf()
            // Claude: iterative path search; recursion would overflow the stack on long seams
            while (true) {
                var u = s; var len = 0
                while (u != t) {
                    var e = current[u]
                    while (e != -1 && !(cap[e] > EPS && level[to[e]] == level[u] + 1)) e = next[e]
                    current[u] = e
                    if (e != -1) { path[len++] = e; u = to[e]; continue }
                    if (u == s) break
                    level[u] = -1
                    u = to[path[--len] xor 1]
                }
                if (u != t) break
                var bottleneck = Float.MAX_VALUE
                for (k in 0 until len) bottleneck = minOf(bottleneck, cap[path[k]])
                for (k in 0 until len) { cap[path[k]] -= bottleneck; cap[path[k] xor 1] += bottleneck }
            }
        }
    }

    /** Returns which nodes the source still reaches after [run]: the source side of the minimum cut. */
    fun sourceSide(s: Int): BooleanArray {
        val seen = BooleanArray(nodes)
        val stack = IntArray(nodes); var top = 0
        stack[top++] = s; seen[s] = true
        while (top > 0) {
            val u = stack[--top]
            var e = head[u]
            while (e != -1) {
                if (cap[e] > EPS && !seen[to[e]]) { seen[to[e]] = true; stack[top++] = to[e] }
                e = next[e]
            }
        }
        return seen
    }

    private companion object { const val EPS = 1e-4f }
}

/**
 * Refines the gyro rotations by matching features between overlapping frames, and picks the focal
 * length that makes the matches agree best. Returns the refined rotations, focal length in pixels and exposure gains.
 *
 * Frame 0 stays fixed and every other frame is pulled weakly toward its gyro reading. Matches that disagree with the first solve are dropped before the final one. A frame
 * whose matches still disagree by more than 2.5°, or whose rotation moves more than 25° from its gyro reading,
 * loses its matches and keeps the gyro reading. If the whole solve stays above 2° it is discarded for the gyro.
 */
private fun refineAlignment(
    frameCount: Int,
    loadFrame: (Int) -> Mat,
    gyroAxes: List<DoubleArray>,
    exifRotations: List<Int>,
    sensorW: Int,
    sensorH: Int,
    nominalF: Double,
    fovDeg: Double
): Alignment {
    var matches = findFeatureMatches(frameCount, loadFrame, gyroAxes, exifRotations, sensorW, sensorH, nominalF, fovDeg)
    Log.d("PhotoSphere", "Alignment: ${matches.size} overlapping pairs, ${matches.sumOf { it.pointsI.size }} matched points")
    if (matches.isEmpty()) return Alignment(gyroAxes, nominalF, solveGains(frameCount, matches))

    val cx = sensorW / 2.0; val cy = sensorH / 2.0

    fun solve(ms: List<FeatureMatch>, f: Double): List<DoubleArray> {
        val raysI = ms.map { mt -> mt.pointsI.map { cameraRay(it, f, cx, cy) } }
        val raysJ = ms.map { mt -> mt.pointsJ.map { cameraRay(it, f, cx, cy) } }
        val axes = gyroAxes.map { it.copyOf() }.toMutableList()
        repeat(15) {
            for (frame in 1 until axes.size) {
                // Kabsch: rotation q (world = q * camera) that best maps this frame's rays onto its neighbours' world rays
                val h = DoubleArray(9)
                var count = 0
                for ((mi, mt) in ms.withIndex()) {
                    val (own, other, otherAxes) = when (frame) {
                        mt.i -> Triple(raysI[mi], raysJ[mi], axes[mt.j])
                        mt.j -> Triple(raysJ[mi], raysI[mi], axes[mt.i])
                        else -> continue
                    }
                    for (k in own.indices) {
                        val a = own[k]; val w = toWorld(otherAxes, other[k])
                        for (r in 0..2) for (c in 0..2) h[r * 3 + c] += a[r] * w[c]
                    }
                    count += own.size
                }
                if (count < 12) continue
                // Claude: the gyro reading counts as ~2 extra points, so a frame whose matches sit in one spot
                // can't spin freely around that spot.
                for (k in 0..8) h[k] += 2.0 * gyroAxes[frame][k]
                val q = kabschRotation(h) ?: continue
                // axes = q^T: row r of the camera rotation is column r of q
                axes[frame] = DoubleArray(9) { idx -> q[(idx % 3) * 3 + idx / 3] }
            }
        }
        return axes
    }

    // Claude: errors are in degrees; in pixels a longer focal length would "win" by squeezing rays, in angles a shorter one would
    fun residuals(ms: List<FeatureMatch>, axes: List<DoubleArray>, f: Double) = ms.map { mt ->
        mt.pointsI.indices.map { k ->
            angleDeg(toWorld(axes[mt.i], cameraRay(mt.pointsI[k], f, cx, cy)), toWorld(axes[mt.j], cameraRay(mt.pointsJ[k], f, cx, cy)))
        }
    }
    fun rms(values: List<Double>) = if (values.isEmpty()) 0.0 else sqrt(values.sumOf { it * it } / values.size)

    // Drop points the first solve can't explain (wrong matches, moving people, parallax) and solve again.
    repeat(2) {
        val res = residuals(matches, solve(matches, nominalF), nominalF)
        val sorted = res.flatten().sorted()
        val limit = (2.5 * sorted[sorted.size / 2]).coerceIn(0.3, 1.5)
        matches = matches.mapIndexedNotNull { mi, mt ->
            // Claude: a pair whose points share one offset is parallax, not bad matches; it still pins the rotation far
            // better than the gyro does, so it gets a limit from its own median instead of being dropped whole
            val pairLimit = maxOf(limit, 2.0 * res[mi].sorted()[res[mi].size / 2]).coerceAtMost(4.0)
            val keep = res[mi].indices.filter { res[mi][it] <= pairLimit }
            if (keep.size >= 12) mt.subset(keep) else null
        }
        Log.d("PhotoSphere", "Alignment: outlier limit ${"%.2f".format(limit)}°, kept ${matches.size} pairs, ${matches.sumOf { it.pointsI.size }} points")
        if (matches.isEmpty()) return Alignment(gyroAxes, nominalF, solveGains(frameCount, matches))
    }
    val gains = solveGains(frameCount, matches)
    val unmatched = (1 until frameCount).count { fr -> matches.none { it.i == fr || it.j == fr } }
    Log.d("PhotoSphere", "Alignment: $unmatched of ${frameCount - 1} frames have no matches left and use the gyro")

    // Claude: pick the focal length before judging frames: a few % off adds up around a ring of 12 frames
    // and drags whole frames 10°+ from the gyro, which would wrongly mark them bad
    var f = nominalF
    if (matches.size >= 8) {
        var bestError = Double.MAX_VALUE
        for (step in -6..6) {
            val candidate = nominalF * (1.0 + step * 0.02)
            val error = rms(residuals(matches, solve(matches, candidate), candidate).flatten()) * candidate
            if (error < bestError) { bestError = error; f = candidate }
        }
        // Claude: a best focal length at the edge of the range means the matches don't pin it down; trust the lens data
        if (abs(f / nominalF - 1.0) > 0.11) f = nominalF
    }

    // A frame that still disagrees with its neighbours, or that the matches drag far from its gyro reading,
    // loses its matches so it keeps the gyro reading and can't pull the others.
    var axes = solve(matches, f)
    repeat(3) {
        val res = residuals(matches, axes, f)
        val reasons = (1 until frameCount).mapNotNull { frame ->
            val own = matches.indices.filter { matches[it].i == frame || matches[it].j == frame }.flatMap { res[it] }
            val frameRms = rms(own)
            val moved = angleDeg(axes[frame].copyOfRange(6, 9), gyroAxes[frame].copyOfRange(6, 9))
            // Claude: frames whose matches agree but sit 12–16° off the gyro are common and stitch cleanly where
            // they are; snapping them back to the gyro left steps against their neighbours
            if (frameRms > 2.5 || moved > 25.0) frame to "$frame (rms ${"%.1f".format(frameRms)}°, moved ${"%.1f".format(moved)}°)" else null
        }
        val badFrames = reasons.map { it.first }.toSet()
        if (badFrames.isEmpty()) return@repeat
        Log.d("PhotoSphere", "Alignment: using gyro for ${reasons.joinToString { it.second }}")
        matches = matches.filter { it.i !in badFrames && it.j !in badFrames }
        axes = solve(matches, f)
    }
    val farFromGyro = (1 until frameCount).mapNotNull { fr ->
        val moved = angleDeg(axes[fr].copyOfRange(6, 9), gyroAxes[fr].copyOfRange(6, 9))
        if (moved > 8.0) "$fr (moved ${"%.1f".format(moved)}°, pitch ${"%.0f".format(Math.toDegrees(asin(gyroAxes[fr][7].coerceIn(-1.0, 1.0))))}°)" else null
    }
    if (farFromGyro.isNotEmpty()) Log.d("PhotoSphere", "Alignment: kept far from the gyro: ${farFromGyro.joinToString()}")

    val finalRms = rms(residuals(matches, axes, f).flatten())
    Log.d("PhotoSphere", "Alignment: focal ${"%.0f".format(nominalF)} -> ${"%.0f".format(f)} px, " +
        "rms error ${"%.2f".format(finalRms)}° (${"%.1f".format(Math.toRadians(finalRms) * f)} px), " +
        "gains ${gains.joinToString { "%.2f".format(it) }}")
    if (finalRms > 2.0) {
        Log.d("PhotoSphere", "Alignment: error too high, falling back to gyro for all frames")
        return Alignment(gyroAxes, nominalF, gains)
    }
    return Alignment(axes, f, gains)
}

/**
 * Returns a brightness gain per frame so overlapping frames agree, from the brightness at matched points.
 *
 * Solves in log space: for each overlapping pair, log gᵢ − log gⱼ should cancel the median log-brightness
 * difference of their matches; a weak pull toward gain 1 keeps unconnected frames unchanged.
 */
private fun solveGains(frameCount: Int, matches: List<FeatureMatch>): List<Double> {
    class PairRatio(val i: Int, val j: Int, val logDiff: Double)
    val pairs = matches.mapNotNull { m ->
        // Skip clipped and near-black points; their brightness says nothing about exposure
        val diffs = m.lumI.indices
            .filter { m.lumI[it] in 12.0..240.0 && m.lumJ[it] in 12.0..240.0 }
            .map { ln(m.lumI[it]) - ln(m.lumJ[it]) }
            .sorted()
        if (diffs.size < 10) null else PairRatio(m.i, m.j, diffs[diffs.size / 2])
    }
    val logGain = DoubleArray(frameCount)
    val prior = 0.1
    repeat(50) {
        for (frame in 0 until frameCount) {
            var sum = 0.0; var weight = prior
            for (p in pairs) {
                // gᵢ·Iᵢ = gⱼ·Iⱼ  ⇒  log gᵢ = log gⱼ − (log Iᵢ − log Iⱼ)
                when (frame) {
                    p.i -> { sum += logGain[p.j] - p.logDiff; weight += 1.0 }
                    p.j -> { sum += logGain[p.i] + p.logDiff; weight += 1.0 }
                }
            }
            logGain[frame] = sum / weight
        }
    }
    return logGain.map { exp(it).coerceIn(0.5, 2.0) }
}

/** Returns the reflection q = V·diag(1, 1, ±1)·Uᵀ (det −1) maximising Σ wᵀ q a for the 3×3 correlation [h] = Σ a wᵀ, or `null`. */
private fun kabschRotation(h: DoubleArray): DoubleArray? {
    val hm = Mat(3, 3, CvType.CV_64F); hm.put(0, 0, *h)
    val w = Mat(); val u = Mat(); val vt = Mat()
    Core.SVDecomp(hm, w, u, vt)
    val uArr = DoubleArray(9); val vtArr = DoubleArray(9)
    u.get(0, 0, uArr); vt.get(0, 0, vtArr)
    hm.release(); w.release(); u.release(); vt.release()
    if (uArr.any { it.isNaN() } || vtArr.any { it.isNaN() }) return null
    // V = vtᵀ; q = V · D · Uᵀ
    fun v(r: Int, c: Int) = vtArr[c * 3 + r]
    fun uT(r: Int, c: Int) = uArr[c * 3 + r]
    fun det(m: (Int, Int) -> Double) =
        m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1)) -
        m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0)) +
        m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0))
    // Claude: forces det(q) = -1. The world (east, up, north) is left-handed while the camera (right, down, forward) is
    // right-handed, so every camera-to-world map is a reflection; a proper rotation could only fit a mirrored layout.
    val d = if (det(::v) * det { r, c -> uArr[r * 3 + c] } > 0) -1.0 else 1.0
    return DoubleArray(9) { idx ->
        val r = idx / 3; val c = idx % 3
        v(r, 0) * uT(0, c) + v(r, 1) * uT(1, c) + d * v(r, 2) * uT(2, c)
    }
}

/**
 * Matches ORB features between every pair of frames whose gyro directions overlap, keeping only
 * matches consistent with a homography. Points are in upright (EXIF-applied) full-size pixel coordinates.
 */
private fun findFeatureMatches(
    frameCount: Int,
    loadFrame: (Int) -> Mat,
    gyroAxes: List<DoubleArray>,
    exifRotations: List<Int>,
    sensorW: Int,
    sensorH: Int,
    nominalF: Double,
    fovDeg: Double
): List<FeatureMatch> {
    val orb = ORB.create(3000)
    val keypoints = mutableListOf<List<Point>>()
    val luminance = mutableListOf<List<Double>>()
    val descriptors = mutableListOf<Mat>()
    for (idx in 0 until frameCount) {
        val mat = loadFrame(idx)
        val scale = minOf(1.0, 1400.0 / maxOf(mat.cols(), mat.rows()))
        val gray = Mat(); Imgproc.cvtColor(mat, gray, Imgproc.COLOR_RGB2GRAY)
        mat.release()
        val small = Mat(); Imgproc.resize(gray, small, Size(), scale, scale, Imgproc.INTER_AREA); gray.release()
        val kp = MatOfKeyPoint(); val desc = Mat()
        orb.detectAndCompute(small, Mat(), kp, desc)
        val blurred = Mat(); Imgproc.blur(small, blurred, Size(9.0, 9.0))
        luminance.add(kp.toList().map { k -> blurred.get(k.pt.y.toInt(), k.pt.x.toInt())?.get(0) ?: 0.0 })
        blurred.release()
        small.release()
        val rot = exifRotations.getOrElse(idx) { ExifInterface.ORIENTATION_NORMAL }
        keypoints.add(kp.toList().map { k ->
            val x = k.pt.x / scale; val y = k.pt.y / scale
            when (rot) {
                ExifInterface.ORIENTATION_ROTATE_90 -> Point(sensorW - y, x)
                ExifInterface.ORIENTATION_ROTATE_180 -> Point(sensorW - x, sensorH - y)
                ExifInterface.ORIENTATION_ROTATE_270 -> Point(y, sensorH - x)
                else -> Point(x, y)
            }
        })
        kp.release()
        descriptors.add(desc)
    }

    val matcher = DescriptorMatcher.create(DescriptorMatcher.BRUTEFORCE_HAMMING)
    val ransacPx = 0.004 * maxOf(sensorW, sensorH)
    var fewMatches = 0; var fewInliers = 0; var gyroMismatch = 0
    val result = mutableListOf<FeatureMatch>()
    for (i in 0 until frameCount) for (j in i + 1 until frameCount) {
        val a = gyroAxes[i]; val b = gyroAxes[j]
        if (angleDeg(a.copyOfRange(6, 9), b.copyOfRange(6, 9)) > fovDeg) continue
        if (descriptors[i].empty() || descriptors[j].empty()) continue

        val knn = mutableListOf<MatOfDMatch>()
        matcher.knnMatch(descriptors[i], descriptors[j], knn, 2)
        // Lowe's ratio test drops ambiguous matches (repeated textures like sky, walls, tiles)
        val good = knn.mapNotNull { m -> m.toArray().takeIf { it.size == 2 && it[0].distance < 0.75f * it[1].distance }?.get(0) }
        knn.forEach { it.release() }
        if (good.size < 15) { fewMatches++; continue }

        val ptsI = good.map { keypoints[i][it.queryIdx] }
        val ptsJ = good.map { keypoints[j][it.trainIdx] }
        val src = MatOfPoint2f(*ptsI.toTypedArray()); val dst = MatOfPoint2f(*ptsJ.toTypedArray())
        val mask = Mat()
        val hom = Calib3d.findHomography(src, dst, Calib3d.RANSAC, ransacPx, mask)
        src.release(); dst.release()
        if (hom == null || hom.empty()) { mask.release(); continue }
        hom.release()
        val inlier = ByteArray(good.size); mask.get(0, 0, inlier); mask.release()
        val keep = good.indices.filter { inlier[it].toInt() != 0 }
        if (keep.size < 12) { fewInliers++; continue }
        // Claude: a pair whose matches point somewhere the gyro says is far away is a repeated texture, not an overlap
        val gyroAngles = keep.map { k ->
            angleDeg(toWorld(a, cameraRay(ptsI[k], nominalF, sensorW / 2.0, sensorH / 2.0)), toWorld(b, cameraRay(ptsJ[k], nominalF, sensorW / 2.0, sensorH / 2.0)))
        }.sorted()
        if (gyroAngles[gyroAngles.size / 2] > 15.0) { gyroMismatch++; continue }
        // Cap points per pair so one textured overlap doesn't dominate the solve
        val chosen = if (keep.size > 300) keep.shuffled(java.util.Random(i * 1000L + j)).take(300) else keep
        val lumI = good.map { luminance[i][it.queryIdx] }
        val lumJ = good.map { luminance[j][it.trainIdx] }
        result.add(FeatureMatch(i, j, chosen.map { ptsI[it] }, chosen.map { ptsJ[it] }, chosen.map { lumI[it] }, chosen.map { lumJ[it] }))
    }
    descriptors.forEach { it.release() }
    Log.d("PhotoSphere", "Matching: ${result.size} pairs kept; rejected $fewMatches with few matches, " +
        "$fewInliers with few geometric inliers, $gyroMismatch far from the gyro")
    return result
}

/** Writes [jpeg] to the shared gallery as Pictures/[folder]/[filename]. */
internal fun saveJpegToGallery(jpeg: ByteArray, filename: String, folder: String) {
    val context = AndroidAppContext.applicationCtx
    try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, filename)
                put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/$folder")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val uri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            if (uri != null) {
                context.contentResolver.openOutputStream(uri)?.use { it.write(jpeg) }
                values.clear()
                values.put(MediaStore.Images.Media.IS_PENDING, 0)
                context.contentResolver.update(uri, values, null, null)
            }
        } else {
            val dir = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES), folder).also { it.mkdirs() }
            val f = File(dir, filename)
            f.writeBytes(jpeg)
            android.media.MediaScannerConnection.scanFile(context, arrayOf(f.absolutePath), null, null)
        }
    } catch (e: Exception) {
        Log.e("PhotoSphere", "save $filename failed", e)
    }
}

/** Saves [jpeg] for the in-app gallery (the cache for a preview) and, unless [isPreview], to the shared gallery; returns the app copy's path. */
internal fun saveOutputImage(jpeg: ByteArray, filename: String, isPreview: Boolean): String {
    val context = AndroidAppContext.applicationCtx
    if (!isPreview) saveJpegToGallery(jpeg, filename, "Prescent/PhotoSphere")
    val dir = if (isPreview) context.cacheDir else File(context.filesDir, "spheres").also { it.mkdirs() }
    val file = File(dir, filename)
    file.writeBytes(jpeg)
    return file.absolutePath
}

/**
 * Returns [jpeg] with a Google Photo Sphere (GPano) XMP block added, describing an equirectangular
 * panorama of [fullW]×[fullH] of which the image holds rows [croppedTop] until `croppedTop + croppedH`.
 *
 * The block goes right after the JFIF header, where readers look for XMP first.
 */
internal fun withPhotoSphereXmp(jpeg: ByteArray, fullW: Int, fullH: Int, croppedTop: Int, croppedH: Int, headingDeg: Float): ByteArray {
    val heading = ((headingDeg % 360f) + 360f) % 360f
    val xmp = """<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>""" +
        """<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">""" +
        """<rdf:Description rdf:about="" xmlns:GPano="http://ns.google.com/photos/1.0/panorama/">""" +
        "<GPano:ProjectionType>equirectangular</GPano:ProjectionType>" +
        "<GPano:UsePanoramaViewer>True</GPano:UsePanoramaViewer>" +
        "<GPano:CroppedAreaImageWidthPixels>$fullW</GPano:CroppedAreaImageWidthPixels>" +
        "<GPano:CroppedAreaImageHeightPixels>$croppedH</GPano:CroppedAreaImageHeightPixels>" +
        "<GPano:FullPanoWidthPixels>$fullW</GPano:FullPanoWidthPixels>" +
        "<GPano:FullPanoHeightPixels>$fullH</GPano:FullPanoHeightPixels>" +
        "<GPano:CroppedAreaLeftPixels>0</GPano:CroppedAreaLeftPixels>" +
        "<GPano:CroppedAreaTopPixels>$croppedTop</GPano:CroppedAreaTopPixels>" +
        "<GPano:PoseHeadingDegrees>$heading</GPano:PoseHeadingDegrees>" +
        "<GPano:InitialViewHeadingDegrees>$heading</GPano:InitialViewHeadingDegrees>" +
        "<GPano:StitchingSoftware>Prescent</GPano:StitchingSoftware>" +
        "</rdf:Description></rdf:RDF></x:xmpmeta>" +
        """<?xpacket end="w"?>"""

    val payload = "http://ns.adobe.com/xap/1.0/".toByteArray(Charsets.UTF_8) + byteArrayOf(0) + xmp.toByteArray(Charsets.UTF_8)
    val segmentLength = payload.size + 2
    val app1 = byteArrayOf(0xFF.toByte(), 0xE1.toByte(), (segmentLength shr 8).toByte(), segmentLength.toByte()) + payload

    // After SOI (2 bytes), and after the JFIF APP0 segment if there is one
    var insertAt = 2
    if ((jpeg[2].toInt() and 0xFF) == 0xFF && (jpeg[3].toInt() and 0xFF) == 0xE0) {
        insertAt = 4 + (((jpeg[4].toInt() and 0xFF) shl 8) or (jpeg[5].toInt() and 0xFF))
    }
    return jpeg.copyOfRange(0, insertAt) + app1 + jpeg.copyOfRange(insertAt, jpeg.size)
}

private fun processHomographyFallback(mats: List<Mat>, isPreview: Boolean): String? {
    val context = AndroidAppContext.applicationCtx
    if (mats.size < 2) return null

    Log.d("PhotoSphere", "Fallback: homography stitching")
    val orb = ORB.create(2000)
    val matcher = DescriptorMatcher.create(DescriptorMatcher.BRUTEFORCE_HAMMING)

    var panorama = mats[0].clone()
    val maxPanoramaW = panorama.cols() * 4

    for (i in 1 until mats.size) {
        Log.d("PhotoSphere", "Stitching frame $i/${mats.size - 1}")
        val next = mats[i]

        val kpPano = MatOfKeyPoint(); val kpNext = MatOfKeyPoint()
        val descPano = Mat(); val descNext = Mat()
        orb.detectAndCompute(panorama, Mat(), kpPano, descPano)
        orb.detectAndCompute(next, Mat(), kpNext, descNext)

        val matches = MatOfDMatch()
        if (descPano.empty() || descNext.empty()) {
            kpPano.release(); kpNext.release(); descPano.release(); descNext.release(); matches.release()
            continue
        }
        matcher.match(descPano, descNext, matches)

        val matchList = matches.toList()
        val goodMatches = matchList.filter { it.distance < 50f }
        if (goodMatches.size < 10) {
            Log.w("PhotoSphere", "Frame $i: only ${goodMatches.size} good matches, skipping")
            kpPano.release(); kpNext.release(); descPano.release(); descNext.release(); matches.release()
            continue
        }

        val srcPts = MatOfPoint2f(); val dstPts = MatOfPoint2f()
        val kpPanoList = kpPano.toList(); val kpNextList = kpNext.toList()
        val srcArr = goodMatches.map { kpNextList[it.trainIdx].pt }.toTypedArray()
        val dstArr = goodMatches.map { kpPanoList[it.queryIdx].pt }.toTypedArray()
        srcPts.fromArray(*srcArr); dstPts.fromArray(*dstArr)

        val inlierMask = Mat()
        val H = Calib3d.findHomography(srcPts, dstPts, Calib3d.RANSAC, 5.0, inlierMask)
        if (H == null) {
            Log.w("PhotoSphere", "Frame $i: homography failed")
            kpPano.release(); kpNext.release(); descPano.release(); descNext.release(); matches.release()
            srcPts.release(); dstPts.release(); inlierMask.release()
            continue
        }

        val h = panorama.rows(); val w = maxPanoramaW
        val warped = Mat()
        Imgproc.warpPerspective(next, warped, H, Size(w.toDouble(), h.toDouble()))

        val extended = Mat(Size(w.toDouble(), h.toDouble()), panorama.type(), Scalar(0.0))
        val roi = extended.submat(0, h, 0, panorama.cols())
        panorama.copyTo(roi); roi.release()

        val mask = Mat()
        Core.inRange(warped, Scalar(1.0, 1.0, 1.0), Scalar(255.0, 255.0, 255.0), mask)
        warped.copyTo(extended, mask); mask.release()
        warped.release()

        panorama.release(); panorama = extended

        kpPano.release(); kpNext.release()
        descPano.release(); descNext.release()
        matches.release(); inlierMask.release(); H.release()
        srcPts.release(); dstPts.release()
    }

    // Crop black borders
    val grayPano = Mat()
    Imgproc.cvtColor(panorama, grayPano, Imgproc.COLOR_BGR2GRAY)
    val panoRows = grayPano.rows(); val panoCols = grayPano.cols()

    var top = 0; var bottom = panoRows - 1
    val rowSum = Mat()
    while (top < bottom) {
        Core.reduce(grayPano.row(top), rowSum, 0, Core.REDUCE_SUM, CvType.CV_64F)
        if (Core.sumElems(rowSum).`val`[0] > 1.0) break; top++
    }
    while (bottom > top) {
        Core.reduce(grayPano.row(bottom), rowSum, 0, Core.REDUCE_SUM, CvType.CV_64F)
        if (Core.sumElems(rowSum).`val`[0] > 1.0) break; bottom--
    }
    var left = 0; var right = panoCols - 1
    val colSum = Mat()
    while (left < right) {
        Core.reduce(grayPano.col(left), colSum, 1, Core.REDUCE_SUM, CvType.CV_64F)
        if (Core.sumElems(colSum).`val`[0] > 1.0) break; left++
    }
    while (right > left) {
        Core.reduce(grayPano.col(right), colSum, 1, Core.REDUCE_SUM, CvType.CV_64F)
        if (Core.sumElems(colSum).`val`[0] > 1.0) break; right--
    }
    grayPano.release(); rowSum.release(); colSum.release()

    val margin = 10
    val cropX = (left - margin).coerceAtLeast(0)
    val cropY = (top - margin).coerceAtLeast(0)
    val cropW = (right - left + margin * 2).coerceAtMost(panoCols - cropX)
    val cropH = (bottom - top + margin * 2).coerceAtMost(panoRows - cropY)
    var cropped = panorama
    if (cropW > 0 && cropH > 0) {
        cropped = Mat(panorama, Rect(cropX, cropY, cropW, cropH))
    }

    val bitmap = Bitmap.createBitmap(cropped.cols(), cropped.rows(), Bitmap.Config.ARGB_8888)
    Utils.matToBitmap(cropped, bitmap)
    if (cropped !== panorama) cropped.release()
    panorama.release()

    val filename = "photosphere_pano_${System.currentTimeMillis()}.jpg"
    val savedPath = if (isPreview) {
        val previewFile = File(context.cacheDir, filename)
        FileOutputStream(previewFile).use { bitmap.compress(Bitmap.CompressFormat.JPEG, 85, it) }
        bitmap.recycle()
        previewFile.absolutePath
    } else {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, filename)
                    put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                    put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/Prescent")
                    put(MediaStore.Images.Media.IS_PENDING, 1)
                }
                val uri = context.contentResolver.insert(
                    MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values
                )
                if (uri != null) {
                    context.contentResolver.openOutputStream(uri)?.use {
                        bitmap.compress(Bitmap.CompressFormat.JPEG, 95, it)
                    }
                    values.clear(); values.put(MediaStore.Images.Media.IS_PENDING, 0)
                    context.contentResolver.update(uri, values, null, null)
                }
            } else {
                val dir = File(
                    Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES),
                    "Prescent"
                ).also { it.mkdirs() }
                val f = File(dir, filename)
                FileOutputStream(f).use { bitmap.compress(Bitmap.CompressFormat.JPEG, 95, it) }
                android.media.MediaScannerConnection.scanFile(
                    context, arrayOf(f.absolutePath), null, null
                )
            }
        } catch (e: Exception) { Log.e("PhotoSphere", "save failed", e) }
        val cacheFile = File(context.cacheDir, filename)
        FileOutputStream(cacheFile).use { bitmap.compress(Bitmap.CompressFormat.JPEG, 95, it) }
        bitmap.recycle()
        cacheFile.absolutePath
    }
    Log.d("PhotoSphere", "Homography stitch complete: $savedPath")
    return savedPath
}
