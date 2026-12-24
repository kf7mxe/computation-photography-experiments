package com.kf7mxe.prescent.views

import android.content.ContentValues
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import com.lightningkite.kiteui.views.AndroidAppContext
import org.opencv.core.*
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.io.File
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.roundToInt

private const val TAG = "MotionMagnify"

/**
 * Returns the recording listed in `paths[0]` (a `frames.txt` of frame names and timestamps) with motion in the
 * [ExtraSettings.magnifyBand] frequencies enlarged [ExtraSettings.magnifyAmount] times, by linear Eulerian video
 * magnification (Wu et al. 2012).
 *
 * Each level of a Laplacian pyramid is band-pass filtered over time and the result amplified and added back; the
 * finest level is left alone, as it holds mostly noise. The preview is small; the full size is also saved as MP4.
 */
internal fun magnifyMotion(paths: List<String>, settings: ExtraSettings, maxSize: Int): ExtraResult? {
    val list = File(paths[0])
    val entries = list.readLines().filter { it.isNotBlank() }.map { it.substringBefore(' ') to it.substringAfter(' ').toLong() }
    if (entries.size < 10) return null
    val fps = (entries.size - 1) / ((entries.last().second - entries.first().second) / 1e9)
    val (low, high) = settings.magnifyBand
    // Claude: first-order low-pass coefficients; their difference is the band-pass
    val aHigh = 1 - exp(-2 * PI * minOf(high.toDouble(), fps / 2.2) / fps)
    val aLow = 1 - exp(-2 * PI * low / fps)
    val levels = 4
    Log.d(TAG, "${entries.size} frames at ${"%.1f".format(fps)} fps, band $low–$high Hz, ×${settings.magnifyAmount}")

    val outDir = File(AndroidAppContext.applicationCtx.cacheDir, "magnify").also { it.deleteRecursively(); it.mkdirs() }
    var ref: Mat? = null
    var lowA: List<Mat>? = null
    var lowB: List<Mat>? = null
    var writer: Mp4Writer? = null
    val video = File(outDir, "magnified.mp4")
    val outFrames = mutableListOf<String>()
    try {
        for ((name, _) in entries) {
            val frame = loadUpright(File(list.parentFile, name).path, if (maxSize > 0) 360 else 0, 0) ?: continue
            // Claude: sizes divisible by 16 suit both the pyramid and the video encoder
            val w = frame.cols() / 16 * 16; val h = frame.rows() / 16 * 16
            val f = Mat(); frame.submat(Rect(0, 0, w, h)).convertTo(f, CvType.CV_32FC3, 1.0 / 255); frame.release()
            val gray = f.luminance()
            if (ref == null) ref = gray.clone()
            // Claude: a tripod still drifts by a pixel or so; that would be magnified into a wobble, so cancel it
            val drift = Imgproc.phaseCorrelate(ref, gray)
            val shift = Mat(2, 3, CvType.CV_64F).apply { put(0, 0, 1.0, 0.0, -drift.x, 0.0, 1.0, -drift.y) }
            Imgproc.warpAffine(f, f, shift, f.size(), Imgproc.INTER_LINEAR, Core.BORDER_REFLECT)
            gray.release(); shift.release()
            Imgproc.cvtColor(f, f, Imgproc.COLOR_RGB2YCrCb)

            val pyramid = laplacianPyramid(f, levels); f.release()
            if (lowA == null) { lowA = pyramid.map { it.clone() }; lowB = pyramid.map { it.clone() } }
            for (l in 1 until levels) {
                val x = pyramid[l]
                Core.addWeighted(lowA[l], 1 - aHigh, x, aHigh, 0.0, lowA[l])
                Core.addWeighted(lowB!![l], 1 - aLow, x, aLow, 0.0, lowB[l])
                val band = Mat(); Core.subtract(lowA[l], lowB[l], band)
                // Claude: colour changes are boosted far less than brightness, or noise turns into colour flicker
                val alpha = settings.magnifyAmount.toDouble() * if (l == 1) 0.5 else 1.0
                Core.multiply(band, Scalar(alpha, alpha * 0.1, alpha * 0.1), band)
                Core.add(x, band, x)
                band.release()
            }
            val out = collapse(pyramid); pyramid.forEach { it.release() }
            Imgproc.cvtColor(out, out, Imgproc.COLOR_YCrCb2RGB)
            val rgb8 = Mat(); out.convertTo(rgb8, CvType.CV_8UC3, 255.0); out.release()
            val bgr = Mat(); Imgproc.cvtColor(rgb8, bgr, Imgproc.COLOR_RGB2BGR)
            val file = File(outDir, "%04d.jpg".format(outFrames.size))
            Imgcodecs.imwrite(file.path, bgr, MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, 85))
            bgr.release()
            outFrames += file.absolutePath
            if (maxSize <= 0) {
                val wr = writer ?: Mp4Writer(video, w, h, fps.roundToInt()).also { writer = it }
                wr.add(rgb8)
            }
            rgb8.release()
        }
        writer?.finish()
    } finally {
        ref?.release(); lowA?.forEach { it.release() }; lowB?.forEach { it.release() }
        writer?.release()
    }
    val note = "Motion ${settings.magnifyAmount.toInt()}× · ${entries.size} frames at ${"%.0f".format(fps)} fps"
    if (maxSize > 0) return ExtraResult(outFrames.firstOrNull(), frames = outFrames, note = note)
    val saved = saveVideoToGallery(video, File(list.parentFile, entries.first().first).path, "magnify") ?: return null
    return ExtraResult(saved, frames = outFrames, note = "$note · saved as a video")
}

private fun laplacianPyramid(image: Mat, levels: Int): MutableList<Mat> {
    val out = mutableListOf<Mat>()
    var current = image.clone()
    repeat(levels - 1) {
        val down = Mat(); Imgproc.pyrDown(current, down)
        val up = Mat(); Imgproc.pyrUp(down, up, current.size())
        Core.subtract(current, up, up)
        out += up
        current.release(); current = down
    }
    out += current
    return out
}

private fun collapse(pyramid: List<Mat>): Mat {
    var current = pyramid.last().clone()
    for (l in pyramid.size - 2 downTo 0) {
        val up = Mat(); Imgproc.pyrUp(current, up, pyramid[l].size())
        Core.add(up, pyramid[l], up)
        current.release(); current = up
    }
    return current
}

/** Encodes RGB frames to an H.264 MP4 at [file]; call [finish] once the last frame is added. */
internal class Mp4Writer(file: File, private val width: Int, private val height: Int, private val fps: Int) {
    private val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
    private val muxer = MediaMuxer(file.path, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
    private val info = MediaCodec.BufferInfo()
    private var track = -1
    private var count = 0L
    private var released = false

    init {
        val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            setInteger(MediaFormat.KEY_BIT_RATE, width * height * 8)
            setInteger(MediaFormat.KEY_FRAME_RATE, fps)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        }
        codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        codec.start()
    }

    fun add(rgb: Mat) {
        val yuv = Mat(); Imgproc.cvtColor(rgb, yuv, Imgproc.COLOR_RGB2YUV_I420)
        val bytes = ByteArray(yuv.total().toInt()).also { yuv.get(0, 0, it) }
        yuv.release()
        val index = nextInput()
        val image = codec.getInputImage(index) ?: error("Encoder gave no input image")
        // Claude: I420 is the full Y plane, then quarter-size U and V; the encoder's planes may be strided
        var offset = 0
        image.planes.forEachIndexed { p, plane ->
            val pw = if (p == 0) width else width / 2; val ph = if (p == 0) height else height / 2
            val buffer = plane.buffer
            for (row in 0 until ph) {
                if (plane.pixelStride == 1) {
                    buffer.position(row * plane.rowStride)
                    buffer.put(bytes, offset + row * pw, pw)
                } else for (col in 0 until pw) buffer.put(row * plane.rowStride + col * plane.pixelStride, bytes[offset + row * pw + col])
            }
            offset += pw * ph
        }
        codec.queueInputBuffer(index, 0, width * height * 3 / 2, count++ * 1_000_000L / fps, 0)
        drain(false)
    }

    fun finish() {
        codec.queueInputBuffer(nextInput(), 0, 0, count * 1_000_000L / fps, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
        drain(true)
        codec.stop()
        if (track >= 0) muxer.stop()
        release()
    }

    /** Frees the encoder and muxer without finishing the file, for when encoding is abandoned; [finish] already does it. */
    fun release() {
        if (released) return
        released = true
        codec.release()
        muxer.release()
    }

    private fun nextInput(): Int {
        while (true) {
            val index = codec.dequeueInputBuffer(10_000)
            if (index >= 0) return index
            drain(false)
        }
    }

    private fun drain(toEnd: Boolean) {
        while (true) {
            val index = codec.dequeueOutputBuffer(info, if (toEnd) 10_000 else 0)
            when {
                index == MediaCodec.INFO_TRY_AGAIN_LATER -> if (!toEnd) return
                index == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> { track = muxer.addTrack(codec.outputFormat); muxer.start() }
                index >= 0 -> {
                    val buffer = codec.getOutputBuffer(index)
                    if (buffer != null && info.size > 0 && info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG == 0 && track >= 0) {
                        muxer.writeSampleData(track, buffer, info)
                    }
                    codec.releaseOutputBuffer(index, false)
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) return
                }
            }
        }
    }
}

/**
 * Copies the MP4 [video] into the gallery's Movies/Prescent, named after [name] and dated when the frame at [source] was taken, and
 * returns [video]'s path, or `null` on failure.
 */
internal fun saveVideoToGallery(video: File, source: String, name: String): String? = try {
    val context = AndroidAppContext.applicationCtx
    val fileName = "prescent_${name}_${System.currentTimeMillis()}.mp4"
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, fileName)
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            put(MediaStore.Video.Media.RELATIVE_PATH, "${Environment.DIRECTORY_MOVIES}/Prescent")
            put(MediaStore.Video.Media.DATE_TAKEN, File(source).lastModified())
        }
        val uri = context.contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values) ?: error("No gallery entry")
        try {
            val out = context.contentResolver.openOutputStream(uri) ?: error("No output stream")
            out.use { video.inputStream().use { inp -> inp.copyTo(it) } }
        } catch (e: Exception) {
            context.contentResolver.delete(uri, null, null)
            throw e
        }
        com.kf7mxe.prescent.utils.currentGallerySave()?.savedUri = uri.toString()
    } else {
        val dir = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MOVIES), "Prescent").also { it.mkdirs() }
        video.copyTo(File(dir, fileName))
    }
    video.absolutePath
} catch (e: Exception) {
    Log.e(TAG, "Couldn't save the video", e)
    null
}
