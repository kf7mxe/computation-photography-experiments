package com.kf7mxe.prescent.views

import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.DngCreator
import android.hardware.camera2.TotalCaptureResult
import android.media.ExifInterface
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Size
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs

private const val TAG = "RawPhoto"

/**
 * Takes one photo on [cameraId] with Camera2 as both `photo.jpg` and `photo.dng` in [dir], and returns the two
 * files in that order, or `null` on failure.
 *
 * The camera must be free, so CameraX has to be unbound first. A small stream runs for up to two seconds first so
 * focus and exposure can settle; [options] (such as manual exposure) apply to it and to the photo.
 *
 * @param rotation the clockwise turn, in degrees, that makes the sensor's image upright.
 */
internal fun captureRawPhoto(
    manager: CameraManager, cameraId: String, dir: File, rotation: Int, options: Map<CaptureRequest.Key<*>, Any>,
): List<File>? {
    val chars = manager.getCameraCharacteristics(cameraId)
    val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return null
    val area = { s: Size -> s.width.toLong() * s.height }
    val rawSize = map.getOutputSizes(ImageFormat.RAW_SENSOR)?.maxByOrNull(area) ?: return null
    val jpegSize = map.getOutputSizes(ImageFormat.JPEG)?.maxByOrNull(area) ?: return null
    // Claude: RAW + JPEG + a small YUV stream is one of the combinations every RAW-capable camera must support
    val meterSize = map.getOutputSizes(ImageFormat.YUV_420_888)?.minByOrNull { abs(area(it) - 640L * 480) } ?: return null

    val thread = HandlerThread("raw-photo").apply { start() }
    val handler = Handler(thread.looper)
    val raw = ImageReader.newInstance(rawSize.width, rawSize.height, ImageFormat.RAW_SENSOR, 1)
    val jpeg = ImageReader.newInstance(jpegSize.width, jpegSize.height, ImageFormat.JPEG, 1)
    val meter = ImageReader.newInstance(meterSize.width, meterSize.height, ImageFormat.YUV_420_888, 2)
    meter.setOnImageAvailableListener({ it.acquireLatestImage()?.close() }, handler)
    val rawImage = AtomicReference<Image?>(null)
    val jpegImage = AtomicReference<Image?>(null)
    val result = AtomicReference<TotalCaptureResult?>(null)
    val done = CountDownLatch(3)
    raw.setOnImageAvailableListener({ rawImage.set(it.acquireNextImage()); done.countDown() }, handler)
    jpeg.setOnImageAvailableListener({ jpegImage.set(it.acquireNextImage()); done.countDown() }, handler)
    var device: CameraDevice? = null
    var session: CameraCaptureSession? = null
    try {
        device = QuadBayerEngine.openCamera(manager, cameraId, handler) ?: return null
        val configured = CountDownLatch(1)
        @Suppress("DEPRECATION")
        device.createCaptureSession(listOf(raw.surface, jpeg.surface, meter.surface), object : CameraCaptureSession.StateCallback() {
            override fun onConfigured(s: CameraCaptureSession) { session = s; configured.countDown() }
            override fun onConfigureFailed(s: CameraCaptureSession) { configured.countDown() }
        }, handler)
        configured.await(5, TimeUnit.SECONDS)
        val s = session ?: return null

        fun CaptureRequest.Builder.withOptions() = apply {
            @Suppress("UNCHECKED_CAST")
            options.forEach { (key, value) -> set(key as CaptureRequest.Key<Any>, value) }
        }

        val settled = CountDownLatch(1)
        val preview = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
            addTarget(meter.surface)
            set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
        }.withOptions().build()
        s.setRepeatingRequest(preview, object : CameraCaptureSession.CaptureCallback() {
            var frames = 0
            override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, r: TotalCaptureResult) {
                val ae = r.get(CaptureResult.CONTROL_AE_STATE)
                val af = r.get(CaptureResult.CONTROL_AF_STATE)
                val aeDone = ae == null || ae == CaptureResult.CONTROL_AE_STATE_CONVERGED || ae == CaptureResult.CONTROL_AE_STATE_LOCKED ||
                    ae == CaptureResult.CONTROL_AE_STATE_FLASH_REQUIRED || r.get(CaptureResult.CONTROL_AE_MODE) == CaptureResult.CONTROL_AE_MODE_OFF
                val afDone = af == null || af != CaptureResult.CONTROL_AF_STATE_PASSIVE_SCAN
                // Claude: the first frames report stale states, so give the camera a few before trusting them
                if (++frames > 5 && aeDone && afDone) settled.countDown()
            }
        }, handler)
        settled.await(2, TimeUnit.SECONDS)
        s.stopRepeating()

        val still = device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
            addTarget(raw.surface)
            addTarget(jpeg.surface)
            set(CaptureRequest.JPEG_ORIENTATION, rotation)
            set(CaptureRequest.JPEG_QUALITY, 95.toByte())
        }.withOptions().build()
        s.capture(still, object : CameraCaptureSession.CaptureCallback() {
            override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, r: TotalCaptureResult) {
                result.set(r); done.countDown()
            }
        }, handler)
        if (!done.await(8, TimeUnit.SECONDS)) { Log.e(TAG, "RAW photo timed out"); return null }

        val jpegFile = File(dir, "photo.jpg")
        val bytes = jpegImage.get()!!.planes[0].buffer.let { b -> ByteArray(b.remaining()).also(b::get) }
        jpegFile.writeBytes(bytes)
        val dngFile = File(dir, "photo.dng")
        DngCreator(chars, result.get()!!).use { dng ->
            dng.setOrientation(when (rotation) {
                90 -> ExifInterface.ORIENTATION_ROTATE_90; 180 -> ExifInterface.ORIENTATION_ROTATE_180
                270 -> ExifInterface.ORIENTATION_ROTATE_270; else -> ExifInterface.ORIENTATION_NORMAL
            })
            dngFile.outputStream().use { dng.writeImage(it, rawImage.get()!!) }
        }
        return listOf(jpegFile, dngFile)
    } catch (e: Throwable) {
        Log.e(TAG, "RAW photo failed", e)
        return null
    } finally {
        rawImage.get()?.close(); jpegImage.get()?.close()
        try { session?.close() } catch (_: Exception) {}
        try { device?.close() } catch (_: Exception) {}
        raw.close(); jpeg.close(); meter.close()
        thread.quitSafely()
    }
}
