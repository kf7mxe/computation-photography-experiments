package com.kf7mxe.prescent.views

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.LensShadingMap
import android.media.Image
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import com.lightningkite.kiteui.views.AndroidAppContext
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.MatOfPoint
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot

private const val TAG = "Astro"

/** Frames during which the phone turned further than this, in degrees, are dropped. */
private const val MAX_MOVE_DEG = 0.1f

/** Scale of the copies used for star alignment. */
private const val ALIGN_SCALE = 0.25

/** Settings for [captureAstro] beyond the exposure itself. */
internal class AstroOptions(
    /** Whether to find the sharpest focus on the stars before the session, instead of trusting "infinity". */
    val starFocus: Boolean,
    /** Whether meteors (streaks seen in a single frame) are added back onto the result. */
    val keepMeteors: Boolean,
)

/** Progress reported by [captureAstro] after each frame. */
internal class AstroProgress(val taken: Int, val kept: Int, val meteors: Int, val previewPath: String?)

/**
 * Captures RAW frames of [exposureNs] at [iso] from camera [cameraId] until [keepGoing] returns `false`, averages
 * them into one low-noise night sky image, saves it to the gallery and returns its path, or `null` when nothing
 * was captured.
 *
 * Every frame is corrected for lens shading, has hot pixels removed and is turned [rotationDegrees] clockwise to
 * stand upright. The sky, found in the first frame, is aligned on the stars so they stay points while the ground
 * stays put. Satellite and plane streaks are left out; meteors are added back when [options] says so. Frames during
 * which [orientation] (azimuth, elevation in degrees) changed are dropped. [onStatus] gets short messages about
 * the current step and [onFrame] the progress after each frame. Blocks, so call it off the main thread.
 */
internal fun captureAstro(
    cameraId: String,
    exposureNs: Long,
    iso: Int,
    rotationDegrees: Int,
    options: AstroOptions,
    keepGoing: () -> Boolean,
    orientation: () -> Pair<Float, Float>,
    onStatus: (String?) -> Unit,
    onFrame: (AstroProgress) -> Unit,
): String? {
    val context = AndroidAppContext.applicationCtx
    val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    val info = QuadBayerEngine.detectRawCapability(manager, cameraId)
    if (!info.supportsRaw) {
        Log.e(TAG, "Camera $cameraId has no RAW output")
        return null
    }
    val thread = HandlerThread("astro-camera").apply { start() }
    val handler = Handler(thread.looper)
    var device: CameraDevice? = null
    var reader: ImageReader? = null
    var session: CameraCaptureSession? = null
    var stack: AstroStack? = null
    var shading: Mat? = null
    var previewFile: File? = null
    try {
        val openedDevice = QuadBayerEngine.openCamera(manager, cameraId, handler) ?: return null
        device = openedDevice
        val openedReader = ImageReader.newInstance(
            info.pixelArraySize.width, info.pixelArraySize.height, ImageFormat.RAW_SENSOR, 2
        )
        reader = openedReader
        val images = LinkedBlockingQueue<Image>()
        openedReader.setOnImageAvailableListener({ r -> r.acquireNextImage()?.let(images::put) }, handler)
        val openedSession = QuadBayerEngine.createSession(openedDevice, openedReader, handler) ?: return null
        session = openedSession

        // Claude: auto white balance stays on so each result reports the gains and colour matrix for this light
        val request = openedDevice.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
            addTarget(openedReader.surface)
            set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
            set(CaptureRequest.SENSOR_SENSITIVITY, iso)
            set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
            set(CaptureRequest.LENS_FOCUS_DISTANCE, 0f) // infinity
            // Claude: RAW skips the vignetting correction; this asks for the map so we can apply it ourselves
            set(CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE, CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE_ON)
        }
        val results = LinkedBlockingQueue<TotalCaptureResult>()
        val callback = object : CameraCaptureSession.CaptureCallback() {
            override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
                results.put(result)
            }
        }
        /** Takes one frame and returns what [use] makes of its pixels and capture result, or `null` when it times out. */
        // Claude: the pixels (~25 MB) are only handed to [use], so they can be freed as soon as it's done with them
        fun <T> shoot(exposure: Long, use: (ShortArray, TotalCaptureResult?) -> T): T? {
            request.set(CaptureRequest.SENSOR_EXPOSURE_TIME, exposure)
            openedSession.capture(request.build(), callback, handler)
            val image = images.poll(exposure / 1_000_000 + 10_000, TimeUnit.MILLISECONDS) ?: return null
            val result = results.poll(2, TimeUnit.SECONDS)
            return use(image.use { QuadBayerEngine.copyRawPixels(it) }, result)
        }

        if (options.starFocus) {
            val best = findStarFocus(minOf(exposureNs, 2_000_000_000L), keepGoing, onStatus) { focus, exposure ->
                request.set(CaptureRequest.LENS_FOCUS_DISTANCE, focus)
                shoot(exposure) { pixels, _ -> starSharpness(pixels, info) }
            }
            request.set(CaptureRequest.LENS_FOCUS_DISTANCE, best)
        }
        onStatus(null)

        var taken = 0
        while (keepGoing()) {
            val before = orientation()
            // Claude: a frame that fails to process (out of memory, say) ends the session; what's stacked is still saved
            val kept = try {
                shoot(exposureNs) { pixels, result ->
                    taken++
                    val moved = orientationChangeDeg(before, orientation())
                    if (moved > MAX_MOVE_DEG) {
                        Log.w(TAG, "Frame $taken dropped: phone turned ${"%.2f".format(moved)}°")
                        onFrame(AstroProgress(taken, stack?.kept ?: 0, stack?.meteors ?: 0, null))
                        return@shoot false
                    }
                    if (shading == null) {
                        result?.get(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP)?.let { map ->
                            shading = shadingGainMosaic(map, info.pixelArraySize.width, info.pixelArraySize.height, info.bayerPattern)
                            Log.d(TAG, "Lens shading map ${map.columnCount}x${map.rowCount}, corner gain ${map.getGainFactor(1, 0, 0)}")
                        }
                    }
                    val frame = rawToUprightRgb(pixels, info, rotationDegrees, shading)
                    val current = stack
                    if (current == null) stack = AstroStack(frame, options.keepMeteors)
                    else current.add(frame)
                    // Claude: auto white balance settles over several captures, so the newest estimate is the best
                    if (result != null) stack!!.updateColor(result)
                    true
                }
            } catch (e: Throwable) {
                Log.e(TAG, "Frame $taken failed, stopping", e)
                break
            }
            if (kept == null) { Log.e(TAG, "Frame ${taken + 1} timed out"); break }
            if (!kept) continue
            val current = stack!!
            val preview = current.render(maxSide = 640)
            val file = File(context.cacheDir, "astro_preview_${System.currentTimeMillis()}.jpg")
            writeJpeg(preview, file)
            preview.release()
            previewFile?.delete(); previewFile = file
            onFrame(AstroProgress(taken, current.kept, current.meteors, file.absolutePath))
        }

        val finished = stack ?: return null
        onStatus("Saving…")
        finished.finish()
        val linear = Mat()
        val final = finished.render(maxSide = null, linear)
        val bitmap = Bitmap.createBitmap(final.cols(), final.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(final, bitmap)
        final.release()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) attachGainmap(bitmap, linear)
        linear.release()
        return saveJpegToGallery(bitmap, "astro").also { bitmap.recycle(); onStatus(null) }
    } finally {
        try { session?.close() } catch (_: Exception) {}
        try { reader?.close() } catch (_: Exception) {}
        try { device?.close() } catch (_: Exception) {}
        stack?.release()
        shading?.release()
        previewFile?.delete()
        thread.quitSafely()
    }
}

/**
 * Returns the focus distance (diopters) at which stars look sharpest, trying a range near infinity.
 *
 * [sharpness] captures one frame at a focus distance and exposure and returns its [starSharpness], or `null` when
 * the capture fails. Returns `0` (infinity) when too few stars
 * are visible to judge.
 */
private fun findStarFocus(
    exposureNs: Long,
    keepGoing: () -> Boolean,
    onStatus: (String?) -> Unit,
    sharpness: (focus: Float, exposureNs: Long) -> Double?,
): Float {
    // Claude: phone "infinity" is often slightly off, and focus calibration is approximate, so search a little past it
    val distances = listOf(0f, 0.05f, 0.1f, 0.15f, 0.2f, 0.3f, 0.4f, 0.55f, 0.7f)
    val scores = mutableListOf<Pair<Float, Double>>()
    for ((i, d) in distances.withIndex()) {
        if (!keepGoing()) break
        onStatus("Focusing on stars… ${i + 1}/${distances.size}")
        val score = sharpness(d, exposureNs) ?: break
        Log.d(TAG, "Focus $d diopters: sharpness $score")
        if (!score.isNaN()) scores += d to score
    }
    val best = scores.maxByOrNull { it.second }
    if (best == null || scores.size < 3) {
        Log.w(TAG, "Too few stars to focus on; using infinity")
        return 0f
    }
    Log.d(TAG, "Star focus: ${best.first} diopters")
    return best.first
}

/**
 * Returns how concentrated the brightest stars in the centre of the RAW mosaic [pixels] are (higher is sharper),
 * or `NaN` when fewer than 5 stars stand out.
 */
private fun starSharpness(pixels: ShortArray, info: RawSensorInfo): Double {
    val w = info.pixelArraySize.width; val h = info.pixelArraySize.height
    val raw = Mat(h, w, CvType.CV_16UC1); raw.put(0, 0, pixels)
    val side = minOf(1024, w, h) and 1.inv()
    val crop = raw.submat((h - side) / 2 and 1.inv(), (h + side) / 2 and 1.inv(), (w - side) / 2 and 1.inv(), (w + side) / 2 and 1.inv())
    // Claude: averaging each 2x2 Bayer cell gives a colour-blind brightness image without demosaicing
    val lum = Mat()
    crop.convertTo(lum, CvType.CV_32F)
    Imgproc.resize(lum, lum, Size(), 0.5, 0.5, Imgproc.INTER_AREA)
    crop.release(); raw.release()
    val background = Mat()
    Imgproc.GaussianBlur(lum, background, Size(0.0, 0.0), 8.0)
    Core.subtract(lum, background, lum)
    background.release()

    val mean = MatOfDouble(); val std = MatOfDouble()
    Core.meanStdDev(lum, mean, std)
    val threshold = mean.toArray()[0] + 5 * std.toArray()[0]
    val dilated = Mat()
    Imgproc.dilate(lum, dilated, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(5.0, 5.0)))
    val peaks = Mat(); val bright = Mat()
    Core.compare(lum, dilated, peaks, Core.CMP_EQ)
    Core.compare(lum, Scalar.all(threshold), bright, Core.CMP_GT)
    Core.bitwise_and(peaks, bright, peaks)
    val points = MatOfPoint()
    Core.findNonZero(peaks, points)
    val positive = Mat(); Core.max(lum, Scalar.all(0.0), positive)
    val boxSum = Mat()
    Imgproc.boxFilter(positive, boxSum, -1, Size(5.0, 5.0), org.opencv.core.Point(-1.0, -1.0), false)
    // Claude: a focused star puts more of its light in its brightest pixel, so peak / surrounding total rises
    val ratios = points.toList()
        .map { p -> lum.get(p.y.toInt(), p.x.toInt())[0] to boxSum.get(p.y.toInt(), p.x.toInt())[0] }
        .sortedByDescending { it.first }
        .take(30)
        .map { (peak, total) -> peak / total.coerceAtLeast(1e-6) }
    lum.release(); dilated.release(); peaks.release(); bright.release(); points.release()
    positive.release(); boxSum.release(); mean.release(); std.release()
    return if (ratios.size < 5) Double.NaN else ratios.average()
}

/**
 * Returns a full-size gain image for a RAW mosaic of [width] x [height] with colour filter [pattern], built from
 * the camera's lens shading [map], so multiplying the mosaic by it undoes vignetting and colour shading.
 */
private fun shadingGainMosaic(map: LensShadingMap, width: Int, height: Int, pattern: Int): Mat {
    // Claude: map channels are R, G on even rows, G on odd rows, B; this says which one sits at each 2x2 position
    val layout = when (pattern) {
        1 -> intArrayOf(1, 0, 3, 2) // GRBG
        2 -> intArrayOf(1, 3, 0, 2) // GBRG
        3 -> intArrayOf(3, 1, 2, 0) // BGGR
        else -> intArrayOf(0, 1, 2, 3) // RGGB
    }
    val halfW = width / 2; val halfH = height / 2
    val planes = (0..3).map { c ->
        val small = Mat(map.rowCount, map.columnCount, CvType.CV_32F)
        for (r in 0 until map.rowCount) for (col in 0 until map.columnCount) {
            small.put(r, col, map.getGainFactor(c, col, r).toDouble())
        }
        val plane = Mat()
        Imgproc.resize(small, plane, Size(halfW.toDouble(), halfH.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
        small.release()
        plane
    }
    // Claude: merging two planes into a 2-channel image and reading it as 1 channel alternates their columns;
    // putting the even-row and odd-row images side by side and halving the width alternates their rows
    fun interleaveColumns(left: Mat, right: Mat) = Mat().also { Core.merge(listOf(left, right), it) }
    val evenRows = interleaveColumns(planes[layout[0]], planes[layout[1]])
    val oddRows = interleaveColumns(planes[layout[2]], planes[layout[3]])
    planes.forEach { it.release() }
    val evenFlat = evenRows.reshape(1); val oddFlat = oddRows.reshape(1)
    val pairs = Mat()
    Core.hconcat(listOf(evenFlat, oddFlat), pairs)
    evenFlat.release(); oddFlat.release(); evenRows.release(); oddRows.release()
    val gains = pairs.reshape(1, halfH * 2)
    pairs.release()
    if (gains.cols() == width && gains.rows() == height) return gains
    // Claude: an odd width or height leaves one edge line, which takes its neighbour's gain
    val padded = Mat()
    Core.copyMakeBorder(gains, padded, 0, height - halfH * 2, 0, width - halfW * 2, Core.BORDER_REPLICATE)
    gains.release()
    return padded
}

/** Returns roughly how many degrees the view direction turned between [a] and [b] (azimuth, elevation). */
internal fun orientationChangeDeg(a: Pair<Float, Float>, b: Pair<Float, Float>): Float {
    val dAz = ((b.first - a.first + 540f) % 360f) - 180f
    val dEl = b.second - a.second
    return hypot(dAz * cos(Math.toRadians(a.second.toDouble())).toFloat(), dEl)
}

/** A straight streak found in a frame, in alignment-copy pixels. */
private class Streak(val x1: Double, val y1: Double, val x2: Double, val y2: Double) {
    val angle = Math.toDegrees(atan2(y2 - y1, x2 - x1))

    /** Returns whether [other] lies along the same line, as a satellite or plane seen in consecutive frames does. */
    fun continues(other: Streak, width: Int): Boolean {
        val dAngle = abs(((angle - other.angle) % 180 + 270) % 180 - 90)
        val length = hypot(x2 - x1, y2 - y1).coerceAtLeast(1e-6)
        val mx = (other.x1 + other.x2) / 2; val my = (other.y1 + other.y2) / 2
        // Claude: distance of the other streak's midpoint from this streak's infinite line
        val distance = abs((x2 - x1) * (y1 - my) - (x1 - mx) * (y2 - y1)) / length
        return dAngle < 5.0 && distance < 0.03 * width
    }
}

/**
 * Running average of upright 16-bit RGB frames, with the sky aligned on the first frame's stars.
 *
 * Straight streaks that weren't in the average so far are left out of it. A streak that doesn't continue into
 * the next frame is taken as a meteor and, when [keepMeteors] is set, added back onto the result.
 * [first] becomes the reference and is released.
 */
private class AstroStack(first: Mat, private val keepMeteors: Boolean) {
    private val acc = Mat(first.size(), CvType.CV_32FC3, Scalar.all(0.0))
    private val count = Mat(first.size(), CvType.CV_32FC1, Scalar.all(0.0))
    private val sky: Mat
    private val ground = Mat()
    private val skySmall: Mat
    private val reference: Mat
    private val hasSky: Boolean
    private var warp = Mat.eye(2, 3, CvType.CV_32F)
    // Claude: a cheap small-scale average, used to spot what's new in each frame
    private val accSmall: Mat
    private val countSmall: Mat
    private var previousStreaks = emptyList<Streak>()
    /** Meteor candidates from the previous frame, with their brightness above the average (normalised RGB). */
    private var pending: Pair<List<Streak>, Mat>? = null
    private var meteorLayer: Mat? = null
    var kept = 0
        private set
    var meteors = 0
        private set

    private var gains = doubleArrayOf(2.0, 1.0, 1.6)
    private var colorMatrix: Mat? = null

    /** Takes the white balance gains and colour matrix the camera reported in [result]. */
    fun updateColor(result: TotalCaptureResult) {
        result.get(CaptureResult.COLOR_CORRECTION_GAINS)?.let { g ->
            gains = doubleArrayOf(g.red.toDouble(), (g.greenEven + g.greenOdd) / 2.0, g.blue.toDouble())
        }
        result.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)?.let { t ->
            colorMatrix?.release()
            colorMatrix = Mat(3, 3, CvType.CV_32F).apply {
                for (row in 0..2) for (col in 0..2) put(row, col, t.getElement(col, row).toDouble())
            }
        }
    }

    init {
        val lum = alignmentCopy(first)
        skySmall = detectSky(lum)
        hasSky = Core.countNonZero(skySmall) > 0.02 * skySmall.total()
        sky = Mat()
        Imgproc.resize(skySmall, sky, first.size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
        Imgproc.threshold(sky, sky, 127.0, 255.0, Imgproc.THRESH_BINARY)
        Core.bitwise_not(sky, ground)
        reference = lum
        accSmall = lum.clone()
        countSmall = Mat(lum.size(), CvType.CV_32F, Scalar.all(1.0))
        Log.d(TAG, "Reference frame ${first.size()}, sky ${"%.0f".format(100.0 * Core.countNonZero(skySmall) / skySmall.total())}%")
        Imgproc.accumulate(first, acc)
        Core.add(count, Scalar.all(1.0), count)
        kept = 1
        first.release()
    }

    /** Adds [frame] to the average and releases it. */
    fun add(frame: Mat) {
        val lum = alignmentCopy(frame)
        if (hasSky) alignSky(lum)
        val fullWarp = warp.clone()
        fullWarp.put(0, 2, warp.get(0, 2)[0] / ALIGN_SCALE)
        fullWarp.put(1, 2, warp.get(1, 2)[0] / ALIGN_SCALE)

        // The small copy as it lines up with the average: sky moved onto the stars, ground left alone
        val lumAligned = lum.clone()
        if (hasSky) {
            val lumWarped = Mat()
            Imgproc.warpAffine(lum, lumWarped, warp, lum.size(), Imgproc.INTER_LINEAR + Imgproc.WARP_INVERSE_MAP)
            lumWarped.copyTo(lumAligned, skySmall)
            lumWarped.release()
        }
        lum.release()
        val (streaks, streakSmall) = findStreaks(lumAligned)

        val warped = Mat()
        if (hasSky) Imgproc.warpAffine(frame, warped, fullWarp, frame.size(), Imgproc.INTER_LINEAR + Imgproc.WARP_INVERSE_MAP)
        val aligned = if (hasSky) warped.also { frame.copyTo(it, ground) } else frame

        // Claude: pixels the warp pulled in from outside the frame carry no data and must not count
        val use = Mat(frame.size(), CvType.CV_8UC1, Scalar.all(255.0))
        if (hasSky) {
            Imgproc.warpAffine(use, use, fullWarp, frame.size(), Imgproc.INTER_NEAREST + Imgproc.WARP_INVERSE_MAP)
            Core.bitwise_or(use, ground, use)
        }
        val streakFull = Mat()
        if (streaks.isNotEmpty()) {
            Imgproc.resize(streakSmall, streakFull, frame.size(), 0.0, 0.0, Imgproc.INTER_NEAREST)
            val notStreak = Mat(); Core.bitwise_not(streakFull, notStreak)
            Core.bitwise_and(use, notStreak, use)
            notStreak.release()
        }

        // Claude: last frame's candidates that this frame continues were satellites or planes, the rest meteors
        pending?.let { (candidates, excess) ->
            val meteorsHere = candidates.filter { c -> streaks.none { c.continues(it, lumAligned.cols()) } }
            if (meteorsHere.size == candidates.size) commitMeteors(excess, meteorsHere.size)
            else if (meteorsHere.isNotEmpty()) Log.d(TAG, "Mixed streaks; keeping none of ${candidates.size}")
            excess.release()
        }
        pending = null
        val fresh = streaks.filter { s -> previousStreaks.none { it.continues(s, lumAligned.cols()) } }
        if (keepMeteors && fresh.isNotEmpty() && fresh.size == streaks.size) {
            pending = fresh to brightnessAboveAverage(aligned, streakFull)
        }
        if (streaks.isNotEmpty()) Log.d(TAG, "Frame ${kept + 1}: ${streaks.size} streak(s), ${fresh.size} new")
        previousStreaks = streaks

        Imgproc.accumulate(aligned, acc, use)
        Core.add(count, Scalar.all(1.0), count, use)
        val useSmall = Mat()
        Core.bitwise_not(streakSmall, useSmall)
        Imgproc.accumulate(lumAligned, accSmall, useSmall)
        Core.add(countSmall, Scalar.all(1.0), countSmall, useSmall)

        useSmall.release(); streakSmall.release(); lumAligned.release(); streakFull.release()
        use.release(); warped.release(); fullWarp.release()
        kept++
        frame.release()
    }

    /** Commits any meteor still waiting for the next frame; call once capturing has ended. */
    fun finish() {
        pending?.let { (candidates, excess) -> commitMeteors(excess, candidates.size); excess.release() }
        pending = null
    }

    private fun commitMeteors(excess: Mat, howMany: Int) {
        val layer = meteorLayer ?: Mat(excess.size(), excess.type(), Scalar.all(0.0)).also { meteorLayer = it }
        Core.max(layer, excess, layer)
        meteors += howMany
        Log.d(TAG, "Meteor(s) kept: $howMany, total $meteors")
    }

    /** Updates [warp] so the sky of the small luminance copy [lum] lines up with the reference stars. */
    private fun alignSky(lum: Mat) {
        val trial = warp.clone()
        try {
            Video.findTransformECC(
                reference, lum, trial, Video.MOTION_EUCLIDEAN,
                TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 60, 1e-5), skySmall, 1
            )
            // Claude: stars drift a few pixels per minute; a big jump means ECC locked onto noise or clouds
            val dx = trial.get(0, 2)[0]; val dy = trial.get(1, 2)[0]
            val angle = Math.toDegrees(atan2(trial.get(1, 0)[0], trial.get(0, 0)[0]))
            if (hypot(dx, dy) < 0.05 * lum.cols() && abs(angle) < 3.0) { warp.release(); warp = trial }
            else { Log.w(TAG, "Rejected star alignment dx=$dx dy=$dy angle=$angle"); trial.release() }
        } catch (e: Exception) {
            Log.w(TAG, "Star alignment failed, reusing previous: ${e.message}")
            trial.release()
        }
    }

    /**
     * Returns the straight streaks in the aligned small copy [lumAligned] that are brighter than the average so far,
     * with a mask (`CV_8U`, alignment-copy size) covering them generously.
     */
    private fun findStreaks(lumAligned: Mat): Pair<List<Streak>, Mat> {
        val mean = Mat(); Core.divide(accSmall, countSmall, mean)
        val diff = Mat(); Core.subtract(lumAligned, mean, diff)
        val m = MatOfDouble(); val sd = MatOfDouble()
        Core.meanStdDev(diff, m, sd)
        val bright = Mat()
        Core.compare(diff, Scalar.all(m.toArray()[0] + 5 * sd.toArray()[0] + 0.002), bright, Core.CMP_GT)
        val lines = Mat()
        // Claude: a generous gap joins the dashes a plane's blinking lights leave
        Imgproc.HoughLinesP(bright, lines, 1.0, Math.PI / 180, 40, 0.06 * lumAligned.cols(), 20.0)
        val streaks = (0 until lines.rows()).map { r ->
            val l = lines.get(r, 0)
            Streak(l[0], l[1], l[2], l[3])
        }
        val mask = Mat.zeros(lumAligned.size(), CvType.CV_8UC1)
        for (s in streaks) {
            Imgproc.line(mask, org.opencv.core.Point(s.x1, s.y1), org.opencv.core.Point(s.x2, s.y2), Scalar.all(255.0), 7)
        }
        mean.release(); diff.release(); m.release(); sd.release(); bright.release(); lines.release()
        return streaks to mask
    }

    /** Returns how much brighter the aligned 16-bit [frame] is than the average inside [mask], as normalised RGB. */
    private fun brightnessAboveAverage(frame: Mat, mask: Mat): Mat {
        val n3 = Mat(); Core.merge(listOf(count, count, count), n3)
        val mean = Mat(); Core.divide(acc, n3, mean)
        n3.release()
        val excess = Mat(); frame.convertTo(excess, CvType.CV_32FC3)
        Core.subtract(excess, mean, excess)
        Core.max(excess, Scalar.all(0.0), excess)
        Core.multiply(excess, Scalar.all(1.0 / 65535), excess)
        val out = Mat(excess.size(), excess.type(), Scalar.all(0.0))
        excess.copyTo(out, mask)
        mean.release(); excess.release()
        return out
    }

    /**
     * Returns the average so far as 8-bit RGB, shrunk to [maxSide] pixels when given; [linear] receives its
     * linear light before the highlight roll-off, as in [renderNightSky].
     */
    fun render(maxSide: Int?, linear: Mat? = null): Mat {
        val scale = maxSide?.let { minOf(1.0, it.toDouble() / maxOf(acc.cols(), acc.rows())) } ?: 1.0
        val sum = Mat(); val n = Mat(); val skyMask = Mat()
        val meteorsMat = Mat()
        if (scale < 1.0) {
            Imgproc.resize(acc, sum, Size(), scale, scale, Imgproc.INTER_AREA)
            Imgproc.resize(count, n, Size(), scale, scale, Imgproc.INTER_AREA)
            Imgproc.resize(sky, skyMask, Size(), scale, scale, Imgproc.INTER_NEAREST)
            meteorLayer?.let { Imgproc.resize(it, meteorsMat, Size(), scale, scale, Imgproc.INTER_AREA) }
        } else {
            acc.copyTo(sum); count.copyTo(n); sky.copyTo(skyMask)
            meteorLayer?.copyTo(meteorsMat)
        }
        val n3 = Mat(); Core.merge(listOf(n, n, n), n3); n.release()
        Core.divide(sum, n3, sum, 1.0 / 65535)
        n3.release()
        if (!meteorsMat.empty()) Core.add(sum, meteorsMat, sum)
        val out = renderNightSky(sum, if (hasSky) skyMask else null, gains, colorMatrix, linear)
        sum.release(); skyMask.release(); meteorsMat.release()
        return out
    }

    fun release() {
        acc.release(); count.release(); sky.release(); ground.release()
        skySmall.release(); reference.release(); warp.release(); colorMatrix?.release()
        accSmall.release(); countSmall.release(); meteorLayer?.release()
        pending?.second?.release()
    }
}

/** Returns a small, blurred luminance copy of the 16-bit RGB [frame] for star alignment and sky detection. */
private fun alignmentCopy(frame: Mat): Mat {
    val gray = Mat()
    Imgproc.cvtColor(frame, gray, Imgproc.COLOR_RGB2GRAY)
    val small = Mat()
    Imgproc.resize(gray, small, Size(), ALIGN_SCALE, ALIGN_SCALE, Imgproc.INTER_AREA)
    gray.release()
    small.convertTo(small, CvType.CV_32F, 1.0 / 65535)
    // Claude: widens each star so neighbouring frames overlap enough for ECC to find the shift
    Imgproc.GaussianBlur(small, small, Size(0.0, 0.0), 1.5)
    return small
}

/**
 * Returns the RAW mosaic [pixels] as black-level-corrected 16-bit RGB, multiplied by the lens [shading] gains when
 * given, with hot pixels removed, turned upright.
 */
private fun rawToUprightRgb(pixels: ShortArray, info: RawSensorInfo, rotationDegrees: Int, shading: Mat?): Mat {
    val h = info.pixelArraySize.height; val w = info.pixelArraySize.width
    val raw = Mat(h, w, CvType.CV_16UC1)
    raw.put(0, 0, pixels)
    val black = info.blackLevel.average()
    val range = info.whiteLevel - black
    val mosaic = Mat()
    raw.convertTo(mosaic, CvType.CV_32F, 1.0 / range, -black / range)
    raw.release()
    if (shading != null) Core.multiply(mosaic, shading, mosaic)
    removeHotPixels(mosaic)
    val mosaic16 = Mat()
    mosaic.convertTo(mosaic16, CvType.CV_16U, 65535.0)
    mosaic.release()
    val rgb = Mat()
    Imgproc.cvtColor(mosaic16, rgb, bayerToRgbCode(info.bayerPattern))
    mosaic16.release()
    return rotateUpright(rgb, rotationDegrees)
}

/** Returns OpenCV's demosaic code for Camera2's colour filter arrangement [pattern], producing RGB. */
private fun bayerToRgbCode(pattern: Int): Int = when (pattern) {
    // Claude: OpenCV names Bayer codes by the 2nd-row/2nd-column pixel, so Camera2's RGGB is OpenCV's "BG"
    1 -> Imgproc.COLOR_BayerGB2RGB // GRBG
    2 -> Imgproc.COLOR_BayerGR2RGB // GBRG
    3 -> Imgproc.COLOR_BayerRG2RGB // BGGR
    else -> Imgproc.COLOR_BayerBG2RGB // RGGB
}

/**
 * Replaces, in the float RAW [mosaic], pixels far brighter than every same-colour neighbour with those neighbours' mean.
 *
 * Long exposures make some sensor pixels glow; a real star spreads over several pixels, so its neighbours stay bright.
 */
private fun removeHotPixels(mosaic: Mat) {
    // Claude: in a Bayer mosaic the same colour repeats every 2 pixels, so neighbours sit on a ring 2 px away
    val ring = Mat.zeros(5, 5, CvType.CV_8U)
    for ((r, c) in listOf(0 to 0, 0 to 2, 0 to 4, 2 to 0, 2 to 4, 4 to 0, 4 to 2, 4 to 4)) ring.put(r, c, 1.0)
    val neighbourMax = Mat()
    Imgproc.dilate(mosaic, neighbourMax, ring)
    val meanKernel = Mat(); ring.convertTo(meanKernel, CvType.CV_32F, 1.0 / 8)
    val neighbourMean = Mat()
    Imgproc.filter2D(mosaic, neighbourMean, -1, meanKernel)
    Core.multiply(neighbourMax, Scalar.all(4.0), neighbourMax)
    Core.add(neighbourMax, Scalar.all(0.02), neighbourMax)
    val hot = Mat()
    Core.compare(mosaic, neighbourMax, hot, Core.CMP_GT)
    neighbourMean.copyTo(mosaic, hot)
    ring.release(); neighbourMax.release(); meanKernel.release(); neighbourMean.release(); hot.release()
}

/**
 * Returns a mask (`CV_8U`, 255 for sky) the size of the luminance image [lum], marking the smooth region that
 * reaches down from the top edge in each column and ends at the first strong edge (horizon, trees, buildings).
 */
internal fun detectSky(lum: Mat): Mat {
    val scale = 256.0 / lum.cols()
    val small = Mat()
    Imgproc.resize(lum, small, Size(), scale, scale, Imgproc.INTER_AREA)
    // Claude: opening removes stars; the log makes a silhouette against a faint sky as strong an edge as by day
    Imgproc.morphologyEx(small, small, Imgproc.MORPH_OPEN, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0)))
    Core.add(small, Scalar.all(1e-3), small)
    Core.log(small, small)
    Imgproc.GaussianBlur(small, small, Size(5.0, 5.0), 0.0)
    val gx = Mat(); val gy = Mat(); val mag = Mat()
    Imgproc.Sobel(small, gx, CvType.CV_32F, 1, 0)
    Imgproc.Sobel(small, gy, CvType.CV_32F, 0, 1)
    Core.magnitude(gx, gy, mag)
    val threshold = maxOf(percentile(mag, 0.5) * 4, 0.15)

    val h = mag.rows(); val w = mag.cols()
    val g = FloatArray(h * w); mag.get(0, 0, g)
    val mask = ByteArray(h * w)
    for (x in 0 until w) {
        var y = 0
        while (y < h && g[y * w + x] < threshold) { mask[y * w + x] = -1; y++ }
    }
    val maskSmall = Mat(h, w, CvType.CV_8UC1)
    maskSmall.put(0, 0, mask)
    Imgproc.medianBlur(maskSmall, maskSmall, 5)
    val out = Mat()
    Imgproc.resize(maskSmall, out, lum.size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
    Imgproc.threshold(out, out, 127.0, 255.0, Imgproc.THRESH_BINARY)
    small.release(); gx.release(); gy.release(); mag.release(); maskSmall.release()
    return out
}

/**
 * Returns the linear camera-RGB [avg] (0..1) as 8-bit sRGB-like RGB with a night look, modifying [avg] in place.
 *
 * Applies the camera's white balance [gains] and [colorMatrix], subtracts most of the sky glow (light pollution)
 * inside [sky] so the sky stays dark, then brightens the ground to a night-time level with highlights rolling off.
 * When given, [linear] receives a quarter-size copy of the brightened linear image before the roll-off, `1` being
 * white, for an HDR gain map.
 */
private fun renderNightSky(avg: Mat, sky: Mat?, gains: DoubleArray, colorMatrix: Mat?, linear: Mat? = null): Mat {
    Core.multiply(avg, Scalar(gains[0], gains[1], gains[2]), avg)
    if (colorMatrix != null) Core.transform(avg, avg, colorMatrix)
    Core.max(avg, Scalar.all(0.0), avg)

    val small = Mat()
    val shrink = minOf(1.0, 256.0 / avg.cols())
    Imgproc.resize(avg, small, Size(), shrink, shrink, Imgproc.INTER_AREA)
    val skySmall = Mat()
    sky?.let { Imgproc.resize(it, skySmall, small.size(), 0.0, 0.0, Imgproc.INTER_NEAREST) }
    val groundSmall = Mat()
    if (sky != null) Core.bitwise_not(skySmall, groundSmall)
    val graySmall = Mat()
    Imgproc.cvtColor(small, graySmall, Imgproc.COLOR_RGB2GRAY)
    val groundShare = if (sky != null) Core.countNonZero(groundSmall).toDouble() / groundSmall.total() else 1.0
    // Claude: exposure follows the ground when there is enough of it, else the whole frame (sky glow included)
    val level = if (sky != null && groundShare > 0.05) Core.mean(graySmall, groundSmall).`val`[0]
        else Core.mean(graySmall).`val`[0]

    val background = if (sky != null) skyBackground(small, skySmall) else null
    if (sky != null && background != null) {
        val soft = Mat()
        sky.convertTo(soft, CvType.CV_32F, 1.0 / 255)
        val blur = ((avg.cols() / 50) or 1).toDouble()
        Imgproc.GaussianBlur(soft, soft, Size(blur, blur), 0.0)
        val soft3 = Mat(); Core.merge(listOf(soft, soft, soft), soft3); soft.release()
        val glow = Mat()
        Imgproc.resize(background, glow, avg.size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
        // Claude: leaving 15% of the glow keeps the sky a deep blue-black rather than flat black
        Core.multiply(glow, soft3, glow, 0.85)
        Core.subtract(avg, glow, avg)
        Core.max(avg, Scalar.all(0.0), avg)
        soft3.release(); glow.release()
    }
    background?.release()

    val gain = (0.05 / level.coerceAtLeast(1e-6)).coerceIn(1.0, 512.0)
    Log.d(TAG, "Render: level=$level gain=$gain")
    Core.multiply(avg, Scalar.all(gain), avg)
    linear?.let { Imgproc.resize(avg, it, Size(), 0.25, 0.25, Imgproc.INTER_AREA) }
    extendedReinhard(avg, white = gain)
    Core.min(avg, Scalar.all(1.0), avg)
    Core.pow(avg, 1.0 / 2.2, avg)
    val out = Mat()
    avg.convertTo(out, CvType.CV_8UC3, 255.0)
    small.release(); skySmall.release(); groundSmall.release(); graySmall.release()
    return out
}

/**
 * Returns the sky glow of the small float RGB image [rgb] as a smooth surface (same size and type), or `null`
 * when [sky] covers too little of it to fit one.
 *
 * Fits a quadratic surface per channel to the median of each mostly-sky grid cell; medians ignore stars, and the
 * quadratic follows the brightening toward the horizon that light pollution causes.
 */
private fun skyBackground(rgb: Mat, sky: Mat): Mat? {
    val w = rgb.cols(); val h = rgb.rows()
    val pixels = FloatArray(w * h * 3); rgb.get(0, 0, pixels)
    val skyBytes = ByteArray(w * h); sky.get(0, 0, skyBytes)
    val cols = 16; val rows = 12
    val samples = mutableListOf<DoubleArray>() // x, y, r, g, b
    for (cy in 0 until rows) for (cx in 0 until cols) {
        val x0 = cx * w / cols; val x1 = (cx + 1) * w / cols
        val y0 = cy * h / rows; val y1 = (cy + 1) * h / rows
        val values = List(3) { mutableListOf<Float>() }
        for (y in y0 until y1) for (x in x0 until x1) {
            if (skyBytes[y * w + x].toInt() == 0) continue
            for (c in 0..2) values[c] += pixels[(y * w + x) * 3 + c]
        }
        if (values[0].size < 0.8 * (x1 - x0) * (y1 - y0)) continue
        val medians = values.map { v -> v.sorted()[v.size / 2].toDouble() }
        samples += doubleArrayOf((x0 + x1) / 2.0 / w, (y0 + y1) / 2.0 / h, medians[0], medians[1], medians[2])
    }
    if (samples.size < 8) {
        Log.w(TAG, "Only ${samples.size} sky samples; skipping gradient removal")
        return null
    }
    fun terms(x: Double, y: Double) = doubleArrayOf(1.0, x, y, x * x, x * y, y * y)
    val a = Mat(samples.size, 6, CvType.CV_64F)
    samples.forEachIndexed { i, sample -> a.put(i, 0, *terms(sample[0], sample[1])) }
    val coefficients = (0..2).map { c ->
        val b = Mat(samples.size, 1, CvType.CV_64F)
        samples.forEachIndexed { i, sample -> b.put(i, 0, sample[2 + c]) }
        val x = Mat()
        Core.solve(a, b, x, Core.DECOMP_SVD)
        DoubleArray(6) { x.get(it, 0)[0] }.also { b.release(); x.release() }
    }
    a.release()
    val surface = FloatArray(w * h * 3)
    for (y in 0 until h) for (x in 0 until w) {
        val t = terms(x.toDouble() / w, y.toDouble() / h)
        for (c in 0..2) surface[(y * w + x) * 3 + c] = coefficients[c].indices.sumOf { coefficients[c][it] * t[it] }.toFloat()
    }
    Log.d(TAG, "Sky gradient fitted from ${samples.size} cells")
    return Mat(h, w, CvType.CV_32FC3).apply { put(0, 0, surface); Core.max(this, Scalar.all(0.0), this) }
}

private fun writeJpeg(rgb: Mat, file: File) {
    val bitmap = Bitmap.createBitmap(rgb.cols(), rgb.rows(), Bitmap.Config.ARGB_8888)
    Utils.matToBitmap(rgb, bitmap)
    FileOutputStream(file).use { bitmap.compress(Bitmap.CompressFormat.JPEG, 85, it) }
    bitmap.recycle()
}
