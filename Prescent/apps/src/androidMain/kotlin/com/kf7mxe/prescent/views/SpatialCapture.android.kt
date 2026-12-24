package com.kf7mxe.prescent.views

import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.Image
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.view.Surface
import androidx.annotation.RequiresApi
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executor
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.math.abs

private const val TAG = "SpatialCapture"

/**
 * Two back lenses that can serve as a stereo pair, already sorted into eyes for the screen rotation they were
 * found for.
 *
 * @property logicalId the camera grouping both lenses, or `null` when they are separate cameras opened one at a time.
 * @property sideBySide whether the lenses sit side by side for that rotation (stacked lenses give no usable 3D),
 *   or `null` when the phone doesn't say where its lenses are; the eye order is then a guess.
 */
internal class StereoLenses(val logicalId: String?, val leftId: String, val rightId: String, val sideBySide: Boolean?)

/**
 * Returns the main and ultrawide back lenses as a stereo pair for the screen [displayRotation] (a `Surface.ROTATION_*`
 * value), or `null` when the phone offers apps only one back lens.
 */
internal fun findStereoLenses(manager: CameraManager, displayRotation: Int): StereoLenses? {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.P) return null
    val back = manager.cameraIdList.filter {
        manager.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
    }
    // Claude: lenses grouped under one logical camera can fire together, so prefer them over separate back cameras
    val logicalId = back.firstOrNull { manager.getCameraCharacteristics(it).physicalCameraIds.size >= 2 }
    val ids = logicalId?.let { manager.getCameraCharacteristics(it).physicalCameraIds.toList() } ?: back
    val lenses = ids.map { id ->
        val c = manager.getCameraCharacteristics(id)
        Triple(id, c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 0f, lensPosition(c))
    }.sortedBy { it.second }.distinctBy { it.second }
    if (lenses.size < 2) return null
    // Claude: shortest focal length is the ultrawide, the next one up the main lens (skipping any telephoto)
    val wide = lenses[0]; val main = lenses[1]
    val mainPose = main.third; val widePose = wide.third
    Log.d(TAG, "Lenses (logical=$logicalId): main ${main.first} f=${main.second} pose=${mainPose?.toList()}, wide ${wide.first} f=${wide.second} pose=${widePose?.toList()}")
    // Claude: missing or identical positions (some phones report all zeros) tell us nothing
    if (mainPose == null || widePose == null ||
        (abs(mainPose[0] - widePose[0]) < 0.001f && abs(mainPose[1] - widePose[1]) < 0.001f)) {
        return StereoLenses(logicalId, main.first, wide.first, sideBySide = null)
    }
    // Claude: lens positions use the phone's own axes (x right, y up, looking at the screen upright),
    // so "screen right" depends on how the screen is turned
    fun screenRight(pose: FloatArray) = when (displayRotation) {
        Surface.ROTATION_90 -> -pose[1]
        Surface.ROTATION_180 -> -pose[0]
        Surface.ROTATION_270 -> pose[1]
        else -> pose[0]
    }
    val mainIsLeft = screenRight(mainPose) < screenRight(widePose)
    val sideBySide = abs(screenRight(mainPose) - screenRight(widePose)) > 0.005f
    return if (mainIsLeft) StereoLenses(logicalId, main.first, wide.first, sideBySide)
    else StereoLenses(logicalId, wide.first, main.first, sideBySide)
}

/** Returns the lens position in metres in the phone's axes, or `null` when the phone doesn't report a usable one. */
private fun lensPosition(c: CameraCharacteristics): FloatArray? {
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R &&
        c.get(CameraCharacteristics.LENS_POSE_REFERENCE) == CameraCharacteristics.LENS_POSE_REFERENCE_UNDEFINED) return null
    return c.get(CameraCharacteristics.LENS_POSE_TRANSLATION)
}

/**
 * Captures one photo through each lens of [lenses] and writes them to [dir] as `left.jpg` and `right.jpg`,
 * returning their paths, or `null` on failure.
 *
 * Grouped lenses fire in the same request when the phone allows it, otherwise one after the other with one
 * metering, so the eyes match. Separate cameras are opened and metered one after the other. [screenDegrees] is
 * the display rotation in degrees. Blocks, so call it off the main thread.
 */
@RequiresApi(Build.VERSION_CODES.P)
internal fun captureStereoPair(manager: CameraManager, lenses: StereoLenses, screenDegrees: Int, dir: File): List<String>? {
    val thread = HandlerThread("spatial-camera").apply { start() }
    val handler = Handler(thread.looper)
    try {
        val files = listOf(lenses.leftId to File(dir, "left.jpg"), lenses.rightId to File(dir, "right.jpg"))
        val logicalId = lenses.logicalId
        if (logicalId == null) {
            // Claude: the second camera can only open once the first is closed, so the shots are ~2 s apart
            return files.map { (id, file) -> captureGroup(manager, id, listOf(id to file), screenDegrees, handler)?.single() ?: return null }
        }
        return captureGroup(manager, logicalId, files, screenDegrees, handler)
    } catch (e: Exception) {
        Log.e(TAG, "Stereo capture failed", e)
        return null
    } finally {
        thread.quitSafely()
    }
}

/**
 * Opens camera [cameraId], meters, and captures one JPEG per entry of [shots] (a physical lens id, or [cameraId]
 * itself, and its file), returning the paths in order, or `null` on failure.
 */
@RequiresApi(Build.VERSION_CODES.P)
private fun captureGroup(manager: CameraManager, cameraId: String, shots: List<Pair<String, File>>, screenDegrees: Int, handler: Handler): List<String>? {
    val executor = Executor { handler.post(it) }
    val device = QuadBayerEngine.openCamera(manager, cameraId, handler) ?: return null
    val readers = mutableListOf<ImageReader>()
    try {
        val meter = meter(device, manager, cameraId, handler) ?: return null
        val sensorDegrees = manager.getCameraCharacteristics(cameraId).get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
        val jpegOrientation = (sensorDegrees - screenDegrees + 360) % 360

        val images = shots.map { LinkedBlockingQueue<Image>() }
        val outputs = shots.mapIndexed { i, (id, _) ->
            val size = manager.getCameraCharacteristics(id).get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?.getOutputSizes(ImageFormat.JPEG)?.maxByOrNull { it.width.toLong() * it.height } ?: return null
            val reader = ImageReader.newInstance(size.width, size.height, ImageFormat.JPEG, 2)
            reader.setOnImageAvailableListener({ r -> r.acquireNextImage()?.let(images[i]::put) }, handler)
            readers += reader
            Log.d(TAG, "Lens $id: JPEG ${size.width}x${size.height}")
            OutputConfiguration(reader.surface).apply { if (id != cameraId) setPhysicalCameraId(id) }
        }

        fun shoot(session: CameraCaptureSession, targets: List<Surface>) {
            val builder = device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                targets.forEach { addTarget(it) }
                set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                set(CaptureRequest.SENSOR_EXPOSURE_TIME, meter.exposureNs)
                set(CaptureRequest.SENSOR_SENSITIVITY, meter.iso)
                set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                set(CaptureRequest.LENS_FOCUS_DISTANCE, meter.focus)
                set(CaptureRequest.JPEG_ORIENTATION, jpegOrientation)
                set(CaptureRequest.JPEG_QUALITY, 95.toByte())
                // Claude: the ultrawide bends straight lines a lot; let the camera straighten both before we compare them
                set(CaptureRequest.DISTORTION_CORRECTION_MODE, CaptureRequest.DISTORTION_CORRECTION_MODE_HIGH_QUALITY)
            }
            session.capture(builder.build(), null, handler)
        }

        val together = outputs.size == 1 || Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && try {
            device.isSessionConfigurationSupported(SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs, executor, NoOpSessionCallback))
        } catch (e: Exception) {
            Log.w(TAG, "Couldn't ask about two-lens sessions: ${e.message}"); false
        }
        if (outputs.size > 1) Log.d(TAG, "Both lenses in one shot: $together")

        if (together) {
            val session = openSession(device, outputs, executor) ?: return null
            shoot(session, outputs.map { it.surface!! })
            val paths = shots.mapIndexed { i, (_, file) -> saveJpeg(images[i], file) }
            session.close()
            return paths.map { it ?: return null }
        }
        // Claude: one session per lens; the pair is ~half a second apart, so the subject should hold still
        return shots.mapIndexed { i, (_, file) ->
            val session = openSession(device, listOf(outputs[i]), executor) ?: return null
            shoot(session, listOf(outputs[i].surface!!))
            val path = saveJpeg(images[i], file)
            session.close()
            path ?: return null
        }
    } finally {
        try { device.close() } catch (_: Exception) {}
        readers.forEach { try { it.close() } catch (_: Exception) {} }
    }
}

private class Metering(val exposureNs: Long, val iso: Int, val focus: Float)

/**
 * Returns the exposure and focus auto-exposure and autofocus settle on, after up to two seconds of preview frames
 * from the logical camera, or `null` if the camera produced none.
 */
@RequiresApi(Build.VERSION_CODES.P)
private fun meter(device: CameraDevice, manager: CameraManager, logicalId: String, handler: Handler): Metering? {
    // Claude: a single cold still capture is metered badly, so let a small preview stream run first
    val size = manager.getCameraCharacteristics(logicalId).get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        ?.getOutputSizes(ImageFormat.YUV_420_888)?.minByOrNull { abs(it.width - 640) } ?: return null
    val reader = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, 2)
    reader.setOnImageAvailableListener({ r -> r.acquireLatestImage()?.close() }, handler)
    val session = openSession(device, listOf(OutputConfiguration(reader.surface)), Executor { handler.post(it) })
        ?: run { reader.close(); return null }
    val settled = CountDownLatch(1)
    var last: TotalCaptureResult? = null
    val request = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
        addTarget(reader.surface)
        set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
    }.build()
    session.setRepeatingRequest(request, object : CameraCaptureSession.CaptureCallback() {
        var frames = 0
        override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
            last = result
            frames++
            val ae = result.get(CaptureResult.CONTROL_AE_STATE)
            val af = result.get(CaptureResult.CONTROL_AF_STATE)
            val aeDone = ae == CaptureResult.CONTROL_AE_STATE_CONVERGED || ae == CaptureResult.CONTROL_AE_STATE_FLASH_REQUIRED
            val afDone = af == CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED || af == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED
            if (frames > 5 && aeDone && afDone) settled.countDown()
        }
    }, handler)
    val converged = settled.await(2, TimeUnit.SECONDS)
    session.close(); reader.close()
    val result = last ?: return null
    return Metering(
        exposureNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 20_000_000L,
        iso = result.get(CaptureResult.SENSOR_SENSITIVITY) ?: 200,
        focus = result.get(CaptureResult.LENS_FOCUS_DISTANCE) ?: 0f,
    ).also { Log.d(TAG, "Metered (settled=$converged): ${it.exposureNs}ns ISO ${it.iso} focus ${it.focus}") }
}

@RequiresApi(Build.VERSION_CODES.P)
private fun openSession(device: CameraDevice, outputs: List<OutputConfiguration>, executor: Executor): CameraCaptureSession? {
    val latch = CountDownLatch(1)
    var session: CameraCaptureSession? = null
    device.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs, executor,
        object : CameraCaptureSession.StateCallback() {
            override fun onConfigured(s: CameraCaptureSession) { session = s; latch.countDown() }
            override fun onConfigureFailed(s: CameraCaptureSession) { latch.countDown() }
        }))
    latch.await(5, TimeUnit.SECONDS)
    return session
}

private object NoOpSessionCallback : CameraCaptureSession.StateCallback() {
    override fun onConfigured(session: CameraCaptureSession) {}
    override fun onConfigureFailed(session: CameraCaptureSession) {}
}

/** Waits up to five seconds for a JPEG from [images], writes it to [file] and returns its path, or `null`. */
private fun saveJpeg(images: LinkedBlockingQueue<Image>, file: File): String? {
    val image = images.poll(5, TimeUnit.SECONDS) ?: return null.also { Log.e(TAG, "No image for ${file.name}") }
    image.use {
        val buffer = it.planes[0].buffer
        val bytes = ByteArray(buffer.remaining()).also(buffer::get)
        file.writeBytes(bytes)
    }
    return file.absolutePath
}
