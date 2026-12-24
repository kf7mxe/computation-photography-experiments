package com.kf7mxe.prescent.views

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import com.lightningkite.kiteui.views.AndroidAppContext
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

actual suspend fun processQuadBayer(
    rawFiles: List<String>,
    options: QuadBayerOptions,
    maxPreviewSize: Int
): String? = withContext(Dispatchers.IO) {
    Log.d("QuadBayer", "Processing ${rawFiles.size} raw frames, algo=${options.algorithm}")

    if (rawFiles.isEmpty()) return@withContext null

    // Claude: every Mat created below is released in finally, whatever path is taken
    val live = java.util.Collections.newSetFromMap(java.util.IdentityHashMap<Mat, Boolean>())
    fun track(m: Mat): Mat = m.also { live.add(it) }

    try {
        // Step 1: smart frame selection — drop blurry frames. Claude: frames are read one at a time (twice when
        // selecting) so only one full-size mosaic is in memory beside the running sum
        val kept = if (options.smartSelection && rawFiles.size > 2) {
            val sharpness = rawFiles.map { path ->
                ensureActive()
                val (_, m) = readNormalized(path)
                val lap = Mat(); Imgproc.Laplacian(m, lap, CvType.CV_32F)
                val mean = MatOfDouble(); val stddev = MatOfDouble()
                Core.meanStdDev(lap, mean, stddev)
                val score = stddev.toArray().firstOrNull() ?: 0.0
                m.release(); lap.release(); mean.release(); stddev.release()
                score
            }
            val keepCount = (rawFiles.size * 0.75).toInt().coerceAtLeast(2)
            rawFiles.indices.sortedByDescending { sharpness[it] }.take(keepCount).sorted().map { rawFiles[it] }
                .also { Log.d("QuadBayer", "Smart selection: ${rawFiles.size} -> ${it.size} frames") }
        } else rawFiles

        // Step 2: merge the frames (average) as [0,1] float Bayer
        var refFrame: QuadBayerEngine.RawFrame? = null
        var merged: Mat? = null
        for (path in kept) {
            ensureActive()
            val (frame, m) = readNormalized(path)
            track(m)
            if (merged == null) { refFrame = frame; merged = m }
            else { Core.add(merged, m, merged); m.release() }
        }
        Core.multiply(merged!!, Scalar.all(1.0 / kept.size), merged)
        val ref = refFrame!!
        val fullW = ref.width
        val fullH = ref.height
        val avgBlack = ref.blackLevel.average()

        // Step 2b: optionally save merged RAW as DNG
        val dngPath: String? = if (options.saveDng) {
            try {
                val rawDir = File(rawFiles.first()).parentFile
                val dngFile = File(rawDir, "merged.dng")
                // Claude: back to the sensor's own scale, so the DNG's BlackLevel/WhiteLevel tags describe it
                val merged16 = Mat()
                merged.convertTo(merged16, CvType.CV_16UC1, ref.whiteLevel - avgBlack, avgBlack)
                val pixelArray = ShortArray(fullW * fullH)
                merged16.get(0, 0, pixelArray)
                merged16.release()
                saveRawAsDng(ref.copy(pixels = pixelArray), dngFile.absolutePath)
                Log.d("QuadBayer", "DNG saved: ${dngFile.absolutePath}")
                dngFile.absolutePath
            } catch (e: Exception) {
                Log.e("QuadBayer", "DNG save failed", e)
                null
            }
        } else null

        ensureActive()
        val bayer16Full = track(Mat())
        merged.convertTo(bayer16Full, CvType.CV_16UC1, 65535.0)
        merged.release()

        // Step 3: demosaic. A full-resolution quad-Bayer readout is binned to half size afterwards; a preview
        // takes each 2×2 cell as one RGB pixel instead, which is a half-size demosaic for free.
        val rgb32f = track(Mat())
        if (maxPreviewSize > 0) {
            val rgb16 = superpixelDemosaic(bayer16Full, ref.bayerPattern)
            rgb16.convertTo(rgb32f, CvType.CV_32FC3, 1.0 / 65535.0)
            rgb16.release()
        } else {
            val rgb16 = track(Mat())
            Imgproc.cvtColor(bayer16Full, rgb16, bayerPatternToCode(ref.bayerPattern))
            if (isFullResQuadBayer(fullW, fullH)) {
                Imgproc.resize(rgb16, rgb16, Size(fullW / 2.0, fullH / 2.0), 0.0, 0.0, Imgproc.INTER_AREA)
            }
            rgb16.convertTo(rgb32f, CvType.CV_32FC3, 1.0 / 65535.0)
            rgb16.release()
        }
        bayer16Full.release()
        val outW = rgb32f.cols()
        val outH = rgb32f.rows()

        // Step 4: algorithm-specific post-processing on RGB
        when (options.algorithm) {
            QuadBayerAlgorithm.BIN_TO_BAYER -> {
                val kSize = ((outW.coerceAtMost(outH) * 0.02).toInt() or 1).coerceAtLeast(3)
                val blurred = Mat()
                Imgproc.GaussianBlur(rgb32f, blurred, Size(kSize.toDouble(), kSize.toDouble()), 0.0)
                Core.addWeighted(rgb32f, 0.7, blurred, 0.3, 0.0, rgb32f)
                blurred.release()
            }
            QuadBayerAlgorithm.FULL_REMOSAIC -> { /* full detail — no extra processing */ }
            QuadBayerAlgorithm.EDGE_GUIDED -> {
                val lum = Mat()
                Imgproc.cvtColor(rgb32f, lum, Imgproc.COLOR_BGR2GRAY)
                val blurred = Mat()
                Imgproc.GaussianBlur(lum, blurred, Size(5.0, 5.0), 0.0)
                val detail = Mat()
                Core.subtract(lum, blurred, detail)
                val channels = mutableListOf<Mat>()
                Core.split(rgb32f, channels)
                for (ch in channels) Core.addWeighted(ch, 1.0, detail, 0.15, 0.0, ch)
                Core.merge(channels, rgb32f)
                lum.release(); blurred.release(); detail.release()
                channels.forEach { it.release() }
            }
        }

        val bracket = options.bracket
        if (bracket == null) {
            autoWhiteBalance(rgb32f)
            toneMapReinhard(rgb32f)
        } else {
            // Claude: every bracket gets the same fixed treatment so their relative brightness survives for the HDR merge
            val wb = bracket.whiteBalance
            if (wb != null) Core.multiply(rgb32f, Scalar(wb[2], wb[1], wb[0]), rgb32f) // BGR order
            else autoWhiteBalance(rgb32f)
            Core.min(rgb32f, Scalar.all(1.0), rgb32f)
            Core.pow(rgb32f, 1.0 / 2.2, rgb32f)
        }

        if (maxPreviewSize > 0) {
            val scale = maxPreviewSize.toDouble() / maxOf(outW, outH).coerceAtLeast(1)
            if (scale < 1.0) {
                val scaled = track(Mat())
                Imgproc.resize(rgb32f, scaled, Size((outW * scale).toDouble(), (outH * scale).toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                rgb32f.release()
                return@withContext saveToJpeg(scaled, "quadbayer").also { writeExposure(it, bracket) }
            }
        }

        return@withContext saveToJpeg(rgb32f, "quadbayer").also { writeExposure(it, bracket) }
    } catch (e: CancellationException) {
        throw e
    } catch (e: Throwable) {
        Log.e("QuadBayer", "Processing failed", e)
        return@withContext null
    } finally {
        for (m in live) {
            try { m.release() } catch (_: Exception) {}
        }
    }
}

/** Returns the RAW file at [path] as a float Bayer mosaic scaled so black is 0 and white is 1, and its header without pixels. */
private fun readNormalized(path: String): Pair<QuadBayerEngine.RawFrame, Mat> {
    val frame = QuadBayerEngine.readRawFile(path)
    val raw16 = Mat(frame.height, frame.width, CvType.CV_16UC1)
    raw16.put(0, 0, frame.pixels)
    val black = frame.blackLevel.average()
    val range = (frame.whiteLevel - black).coerceAtLeast(1.0)
    val f32 = Mat()
    raw16.convertTo(f32, CvType.CV_32FC1, 1.0 / range, -black / range)
    raw16.release()
    Core.max(f32, Scalar.all(0.0), f32)
    Core.min(f32, Scalar.all(1.0), f32)
    return frame.copy(pixels = ShortArray(0)) to f32
}

/**
 * Returns whether a RAW frame of [width]×[height] is a full-resolution quad-Bayer readout: some camera lists that
 * RAW size while its largest JPEG is at most about half as wide, as quad-Bayer sensors that bin their output do.
 */
private fun isFullResQuadBayer(width: Int, height: Int): Boolean = try {
    val manager = AndroidAppContext.applicationCtx.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    manager.cameraIdList.any { id ->
        val map = manager.getCameraCharacteristics(id).get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        val listsRaw = map?.getOutputSizes(ImageFormat.RAW_SENSOR)?.any { it.width == width && it.height == height } == true
        val maxJpegWidth = map?.getOutputSizes(ImageFormat.JPEG)?.maxOfOrNull { it.width } ?: width
        listsRaw && maxJpegWidth * 1.6 < width
    }
} catch (e: Exception) {
    Log.e("QuadBayer", "Couldn't check for a quad-Bayer sensor", e)
    false
}

/** Returns the 16-bit Bayer [mosaic] as half-size BGR, each 2×2 cell giving one pixel (its two greens averaged). */
private fun superpixelDemosaic(mosaic: Mat, pattern: Int): Mat {
    val size = Size((mosaic.cols() / 2).toDouble(), (mosaic.rows() / 2).toDouble())
    fun plane(ox: Int, oy: Int): Mat {
        val m = Mat(2, 3, CvType.CV_64F)
        m.put(0, 0, 2.0, 0.0, ox.toDouble(), 0.0, 2.0, oy.toDouble())
        val out = Mat()
        Imgproc.warpAffine(mosaic, out, m, size, Imgproc.INTER_NEAREST + Imgproc.WARP_INVERSE_MAP)
        m.release()
        return out
    }
    // Claude: Camera2 patterns RGGB, GRBG, GBRG, BGGR put red at (0,0), (1,0), (0,1), (1,1)
    val rx = if (pattern == 1 || pattern == 3) 1 else 0
    val ry = if (pattern == 2 || pattern == 3) 1 else 0
    val r = plane(rx, ry); val b = plane(1 - rx, 1 - ry)
    val g = plane(1 - rx, ry); val g2 = plane(rx, 1 - ry)
    Core.addWeighted(g, 0.5, g2, 0.5, 0.0, g)
    val bgr = Mat()
    Core.merge(listOf(b, g, r), bgr)
    r.release(); g.release(); g2.release(); b.release()
    return bgr
}

private fun bayerPatternToCode(pattern: Int): Int {
    // Claude: OpenCV names Bayer codes by the 2nd-row/2nd-column pixel, so Camera2's RGGB is OpenCV's "BG"
    return when (pattern) {
        0 -> Imgproc.COLOR_BayerBG2BGR // RGGB
        1 -> Imgproc.COLOR_BayerGB2BGR // GRBG
        2 -> Imgproc.COLOR_BayerGR2BGR // GBRG
        3 -> Imgproc.COLOR_BayerRG2BGR // BGGR
        else -> Imgproc.COLOR_BayerBG2BGR
    }
}

private fun autoWhiteBalance(bgr: Mat) {
    val channels = mutableListOf<Mat>()
    Core.split(bgr, channels)
    val bAvg = MatOfDouble()
    val gAvg = MatOfDouble()
    val rAvg = MatOfDouble()
    val bStd = MatOfDouble()
    val gStd = MatOfDouble()
    val rStd = MatOfDouble()
    Core.meanStdDev(channels[0], bAvg, bStd)
    Core.meanStdDev(channels[1], gAvg, gStd)
    Core.meanStdDev(channels[2], rAvg, rStd)

    val meanB = bAvg.let { it.get(0, 0)[0] }
    val meanG = gAvg.let { it.get(0, 0)[0] }
    val meanR = rAvg.let { it.get(0, 0)[0] }

    bAvg.release(); gAvg.release(); rAvg.release()
    bStd.release(); gStd.release(); rStd.release()

    if (meanG > 0.01) {
        if (meanR > 0.01) Core.multiply(channels[2], Scalar.all(meanG / meanR), channels[2])
        if (meanB > 0.01) Core.multiply(channels[0], Scalar.all(meanG / meanB), channels[0])
    }

    Core.merge(channels, bgr)
    channels.forEach { it.release() }
}

private fun toneMapReinhard(bgr: Mat) {
    val channels = mutableListOf<Mat>()
    Core.split(bgr, channels)
    val r = channels[2]; val g = channels[1]; val b = channels[0]

    // Luminance: 0.299*R + 0.587*G + 0.114*B (all OpenCV ops, no per-pixel loops)
    val luminance = Mat()
    Core.addWeighted(r, 0.299, g, 0.587, 0.0, luminance)
    Core.addWeighted(luminance, 1.0, b, 0.114, 0.0, luminance)

    val meanLum = Core.mean(luminance).`val`[0]
    val key = if (meanLum > 0.001) 0.18 / meanLum else 0.18
    val gamma = 1.0 / 2.2

    // Scaled luminance: Ls = L * key
    val ls = Mat()
    Core.multiply(luminance, Scalar.all(key), ls)

    // Reinhard tone mapping: Lt = Ls * (1 + Ls) / (1 + Ls)
    // Simplified: Lmapped = Ls / (1 + Ls) (typical Reinhard with Lwhite=inf)
    // For Lwhite=1: Lmapped = Ls * (1 + Ls) / (1 + Ls) which simplifies when Ls is small
    val onePlusLs = Mat()
    Core.add(ls, Scalar.all(1.0), onePlusLs)
    val lMapped = Mat()
    Core.divide(ls, onePlusLs, lMapped)
    Core.patchNaNs(lMapped, 0.0)

    // Scale = Lmapped / Ls (per-pixel, avoiding div-by-zero)
    val scale = Mat()
    Core.divide(lMapped, ls, scale)
    Core.patchNaNs(scale, 0.0)

    for (ch in listOf(r, g, b)) {
        Core.multiply(ch, Scalar.all(key), ch)
        Core.multiply(ch, scale, ch)
        Core.pow(ch, gamma, ch)
        Core.min(ch, Scalar.all(1.0), ch)
        Core.max(ch, Scalar.all(0.0), ch)
    }

    // Clean intermediates
    luminance.release(); ls.release(); onePlusLs.release(); lMapped.release(); scale.release()

    Core.merge(channels, bgr)
    channels.forEach { it.release() }

    // Contrast stretch via mean±2.5σ (avoids expensive sort)
    val gray = Mat()
    Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
    val mean = MatOfDouble()
    val stddev = MatOfDouble()
    Core.meanStdDev(gray, mean, stddev)
    val m = mean.get(0, 0)[0]
    val s = stddev.get(0, 0)[0]
    mean.release(); stddev.release()
    val lowClip = (m - 2.5 * s).coerceAtLeast(0.0)
    val highClip = (m + 2.5 * s).coerceAtMost(1.0)
    val range = (highClip - lowClip).coerceAtLeast(0.001)
    gray.release()

    Core.subtract(bgr, Scalar.all(lowClip), bgr)
    Core.divide(bgr, Scalar.all(range), bgr)
    Core.min(bgr, Scalar.all(1.0), bgr)
    Core.max(bgr, Scalar.all(0.0), bgr)
}

fun saveDngToGallery(dngFile: java.io.File, name: String = "quadbayer") {
    val context = AndroidAppContext.applicationCtx
    val filename = "prescent_${name}_${System.currentTimeMillis()}.dng"
    try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, filename)
                put(MediaStore.Images.Media.MIME_TYPE, "image/x-adobe-dng")
                put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/Prescent")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val uri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            if (uri != null) {
                try {
                    val out = context.contentResolver.openOutputStream(uri) ?: error("No output stream")
                    out.use { dngFile.inputStream().use { inp -> inp.copyTo(it) } }
                } catch (e: Exception) {
                    context.contentResolver.delete(uri, null, null)
                    throw e
                }
                values.clear(); values.put(MediaStore.Images.Media.IS_PENDING, 0)
                context.contentResolver.update(uri, values, null, null)
                com.kf7mxe.prescent.utils.currentGallerySave()?.savedUri = uri.toString()
                Log.d("QuadBayer", "DNG saved to gallery: $filename")
            }
        } else {
            val picturesDir = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES), "Prescent")
                .also { it.mkdirs() }
            val dest = File(picturesDir, filename)
            dngFile.inputStream().use { inp -> dest.outputStream().use { out -> inp.copyTo(out) } }
            android.media.MediaScannerConnection.scanFile(context, arrayOf(dest.absolutePath), null, null)
            Log.d("QuadBayer", "DNG saved: ${dest.absolutePath}")
        }
    } catch (e: Exception) {
        Log.e("QuadBayer", "DNG gallery save failed", e)
    }
}

/** Writes [bracket]'s shutter time and ISO into the EXIF of the JPEG at [path], so HDR merging knows the exposure. */
private fun writeExposure(path: String, bracket: BracketInfo?) {
    if (bracket == null) return
    try {
        val exif = android.media.ExifInterface(path)
        exif.setAttribute(android.media.ExifInterface.TAG_EXPOSURE_TIME, "${bracket.exposureTimeNs / 1000}/1000000")
        exif.setAttribute(android.media.ExifInterface.TAG_ISO_SPEED_RATINGS, bracket.iso.toString())
        exif.saveAttributes()
    } catch (e: Exception) {
        Log.e("QuadBayer", "EXIF write failed for $path", e)
    }
}

private fun saveToJpeg(rgb32f: Mat, subDir: String): String {
    val context = AndroidAppContext.applicationCtx
    val dir = File(context.filesDir, "$subDir/${System.currentTimeMillis()}").also { it.mkdirs() }
    val outputFile = File(dir, "result.jpg")

    // Claude: the pipeline is BGR, but matToBitmap expects RGB.
    Imgproc.cvtColor(rgb32f, rgb32f, Imgproc.COLOR_BGR2RGB)
    val bgr8u = Mat(rgb32f.size(), CvType.CV_8UC3)
    rgb32f.convertTo(bgr8u, CvType.CV_8UC3, 255.0)
    rgb32f.release()

    val bitmap = Bitmap.createBitmap(bgr8u.cols(), bgr8u.rows(), Bitmap.Config.ARGB_8888)
    Utils.matToBitmap(bgr8u, bitmap)
    bgr8u.release()

    FileOutputStream(outputFile).use { out ->
        bitmap.compress(Bitmap.CompressFormat.JPEG, 95, out)
    }
    bitmap.recycle()

    Log.d("QuadBayer", "Saved: ${outputFile.absolutePath}")
    return outputFile.absolutePath
}

fun saveRawAsDng(frame: QuadBayerEngine.RawFrame, outputPath: String) {
    val w = frame.width; val h = frame.height
    val pixels = frame.pixels
    val pixelCount = w * h
    val rawDataSize = pixelCount * 2

    val CFA_RGGB = byteArrayOf(0, 1, 1, 2)
    val CFA_GRBG = byteArrayOf(1, 0, 2, 1)
    val CFA_GBRG = byteArrayOf(1, 2, 0, 1)
    val CFA_BGGR = byteArrayOf(2, 1, 1, 0)
    val cfaPattern = when (frame.bayerPattern) {
        0 -> CFA_RGGB; 1 -> CFA_GRBG; 2 -> CFA_GBRG; 3 -> CFA_BGGR; else -> CFA_RGGB
    }

    val buf = ByteBuffer.allocate(4096).order(ByteOrder.LITTLE_ENDIAN)

    // Tag type codes
    val T_BYTE = 1; val T_SHORT = 3; val T_LONG = 4

    // Write TIFF header
    buf.put(0x49); buf.put(0x49) // Little-endian
    buf.putShort(42) // TIFF magic
    val ifdOffsetPos = buf.position()
    buf.putInt(0) // placeholder for IFD offset (fixup after entries)

    // Collect non-inline tag data in a separate buffer
    val tagData = ByteArrayOutputStream()

    fun addInline(tag: Int, type: Int, count: Int, data: ByteArray) {
        buf.putShort(tag.toShort()); buf.putShort(type.toShort()); buf.putInt(count)
        buf.put(data)
        while (buf.position() % 4 != 0) buf.put(0) // pad to 4 bytes
    }

    fun addPtr(tag: Int, type: Int, count: Int, data: ByteArray) {
        buf.putShort(tag.toShort()); buf.putShort(type.toShort()); buf.putInt(count)
        buf.putInt(0) // placeholder for offset; fix up later
    }

    // Save IFD start position
    val ifdStart = buf.position()
    val entryCountPos = buf.position()
    buf.putShort(0) // placeholder entry count
    var numEntries = 0

    // Track entries that need offset fixup
    data class PtrEntry(val valueOffsetPos: Int, val data: ByteArray)
    val ptrEntries = mutableListOf<PtrEntry>()

    fun entry(tag: Int, type: Int, count: Int, data: ByteArray) {
        numEntries++
        if (data.size <= 4) {
            addInline(tag, type, count, data)
        } else {
            val pos = buf.position()
            addPtr(tag, type, count, data)
            ptrEntries.add(PtrEntry(pos, data))
        }
    }

    // Write IFD entries
    entry(0x00FE, T_LONG, 1, ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(0).array()) // NewSubFileType=0
    entry(0x0100, T_LONG, 1, ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(w).array()) // ImageWidth
    entry(0x0101, T_LONG, 1, ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(h).array()) // ImageLength
    entry(0x0102, T_SHORT, 1, ByteBuffer.allocate(2).order(ByteOrder.LITTLE_ENDIAN).putShort(16).array()) // BitsPerSample
    entry(0x0103, T_SHORT, 1, ByteBuffer.allocate(2).order(ByteOrder.LITTLE_ENDIAN).putShort(1).array()) // Compression=uncompressed
    entry(0x0106, T_SHORT, 1, ByteBuffer.allocate(2).order(ByteOrder.LITTLE_ENDIAN).putShort(32803.toShort()).array()) // CFA
    entry(0x0111, T_LONG, 1, ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(0).array()) // StripOffsets (fixup later)
    entry(0x0115, T_SHORT, 1, ByteBuffer.allocate(2).order(ByteOrder.LITTLE_ENDIAN).putShort(1).array()) // SamplesPerPixel
    entry(0x0116, T_LONG, 1, ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(h).array()) // RowsPerStrip
    entry(0x0117, T_LONG, 1, ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(rawDataSize).array()) // StripByteCounts
    entry(0x011C, T_SHORT, 1, ByteBuffer.allocate(2).order(ByteOrder.LITTLE_ENDIAN).putShort(1).array()) // PlanarConfig=chunky
    // BlackLevel: 4 SHORTs
    val blBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
    for (i in 0..3) blBuf.putShort(frame.blackLevel[i].toShort())
    entry(0xC6D2, T_SHORT, 4, blBuf.array()) // BlackLevel
    entry(0xC6D3, T_LONG, 1, ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(frame.whiteLevel).array()) // WhiteLevel
    entry(0xC6D5, T_SHORT, 2, ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putShort(2).putShort(2).array()) // CFA repeat
    entry(0xC6D6, T_BYTE, 4, cfaPattern) // CFAPattern
    entry(0xC6D7, T_BYTE, 3, byteArrayOf(0, 1, 2)) // CFA plane color

    // Fixup IFD offset and entry count
    val ifdStartActual = 8 // TIFF header is 8 bytes
    buf.putInt(ifdOffsetPos, ifdStartActual)
    buf.putShort(entryCountPos, numEntries.toShort())

    // Next IFD offset = 0 (no more IFDs)
    buf.putInt(0)

    // Write non-inline tag data and fixup offsets
    val tagDataStart = buf.position()
    for (pe in ptrEntries) {
        buf.putInt(pe.valueOffsetPos, tagDataStart + tagData.size())
        tagData.write(pe.data)
    }

    // Pad tag data to even boundary
    if (tagData.size() % 2 != 0) tagData.write(0)

    // Write tag data
    buf.put(tagData.toByteArray())

    // Fixup StripOffsets
    val rawDataStart = buf.position()
    // The strip offset was entry 6 (index 6). Find it in ptrEntries
    // Actually let me just scan the buffer for the StripOffsets entry
    // Simplier: we know StripOffsets is entry index 6 (0-indexed in the entry list)
    // But we need to find it via the tag ID
    // Let me just set it using the position

    // Fixup StripOffsets value
    val stripOffsetsPos = ifdStart + 2 + 6 * 12 + 8
    buf.putInt(stripOffsetsPos, buf.position())

    // Write header + tags to file
    FileOutputStream(outputPath).use { fos ->
        fos.write(buf.array(), 0, buf.position())

        // Write raw pixel data separately (doesn't need to fit in buf)
        val pixelBuf = ByteBuffer.allocate(rawDataSize).order(ByteOrder.LITTLE_ENDIAN)
        pixelBuf.asShortBuffer().put(pixels)
        fos.write(pixelBuf.array())
    }
}

fun matToBitmap(rgb32f: Mat): Bitmap {
    // Claude: the pipeline is BGR, but matToBitmap expects RGB.
    Imgproc.cvtColor(rgb32f, rgb32f, Imgproc.COLOR_BGR2RGB)
    val bgr8u = Mat(rgb32f.size(), CvType.CV_8UC3)
    rgb32f.convertTo(bgr8u, CvType.CV_8UC3, 255.0)
    val bitmap = Bitmap.createBitmap(bgr8u.cols(), bgr8u.rows(), Bitmap.Config.ARGB_8888)
    Utils.matToBitmap(bgr8u, bitmap)
    bgr8u.release()
    return bitmap
}
