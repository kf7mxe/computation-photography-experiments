package com.kf7mxe.prescent.views

import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Range
import android.util.Size
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.core.Camera
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

data class RawSensorInfo(
    val supportsRaw: Boolean = false,
    val pixelArraySize: Size = Size(0, 0),
    val bayerPattern: Int = -1,
    val whiteLevel: Int = 4095,
    val blackLevel: IntArray = intArrayOf(64, 64, 64, 64),
    val bitDepth: Int = 10,
    val physicalSize: android.util.SizeF? = null
)

/** Holds a fixed exposure; [whiteBalance] is the red, green, blue gains auto white balance chose, when metered. */
data class ManualExposure(val exposureTimeNs: Long, val iso: Int, val whiteBalance: List<Double>? = null)

object QuadBayerEngine {
    private const val TAG = "QuadBayerEngine"
    private const val HEADER_MAGIC = 0x59414251
    private const val HEADER_SIZE = 40
    private const val TIMEOUT_SECONDS = 8L

    data class RawFrame(
        val width: Int,
        val height: Int,
        val bitDepth: Int,
        val bayerPattern: Int,
        val blackLevel: IntArray,
        val whiteLevel: Int,
        val pixels: ShortArray
    )

    fun detectRawCapability(cameraManager: CameraManager, cameraId: String): RawSensorInfo {
        return try {
            val chars = cameraManager.getCameraCharacteristics(cameraId)
            val capabilities = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
            val supportsRaw = capabilities?.contains(
                CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_RAW
            ) ?: false
            if (!supportsRaw) return RawSensorInfo()

            val sensorSize = chars.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
                ?: return RawSensorInfo()
            // Claude: the RAW stream must use a size the stream map lists; the pixel array size isn't always one.
            val rawSizes = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?.getOutputSizes(ImageFormat.RAW_SENSOR)
            if (rawSizes.isNullOrEmpty()) return RawSensorInfo()
            val pixelArraySize = if (rawSizes.contains(sensorSize)) sensorSize
                else rawSizes.maxByOrNull { it.width.toLong() * it.height }!!

            val whiteLevel = chars.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 4095
            val blackPattern = chars.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)
            val blackLevel = if (blackPattern != null) {
                intArrayOf(
                    blackPattern.getOffsetForIndex(0, 0),
                    blackPattern.getOffsetForIndex(1, 0),
                    blackPattern.getOffsetForIndex(0, 1),
                    blackPattern.getOffsetForIndex(1, 1)
                )
            } else intArrayOf(64, 64, 64, 64)

            val cfa = chars.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
                ?: CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB

            val bitDepth = when {
                whiteLevel <= 255 -> 8
                whiteLevel <= 1023 -> 10
                whiteLevel <= 4095 -> 12
                whiteLevel <= 16383 -> 14
                else -> 16
            }
            val physicalSize = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)

            RawSensorInfo(
                supportsRaw = true,
                pixelArraySize = pixelArraySize,
                bayerPattern = cfa,
                whiteLevel = whiteLevel,
                blackLevel = blackLevel,
                bitDepth = bitDepth,
                physicalSize = physicalSize
            )
        } catch (e: Exception) {
            Log.e(TAG, "Failed to detect RAW capability for $cameraId", e)
            RawSensorInfo()
        }
    }

    fun getCameraId(camera: Camera): String? {
        return try {
            Camera2CameraInfo.from(camera.cameraInfo).cameraId
        } catch (e: Exception) {
            Log.e(TAG, "Failed to get Camera2 camera ID", e)
            null
        }
    }

    fun getSensorInfo(context: Context, cameraId: String): SensorBounds {
        return try {
            val mgr = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            val chars = mgr.getCameraCharacteristics(cameraId)
            val expRange = chars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
            val isoRange = chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
            SensorBounds(
                exposureRange = expRange ?: Range(1000L, 1000000000L),
                isoRange = isoRange ?: Range(100, 3200)
            )
        } catch (_: Exception) {
            SensorBounds()
        }
    }

    fun measureAutoExposure(context: Context, cameraId: String, info: RawSensorInfo, bounds: SensorBounds): ManualExposure? {
        val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val thread = HandlerThread("quadbayer-meter").apply { start() }
        val handler = Handler(thread.looper)
        val discardListener = ImageReader.OnImageAvailableListener { r -> r.acquireNextImage()?.close() }
        var session: CameraCaptureSession? = null
        var reader: ImageReader? = null
        var device: CameraDevice? = null
        try {
            val openedDevice = openCamera(manager, cameraId, handler) ?: return null
            device = openedDevice
            val openedReader = ImageReader.newInstance(info.pixelArraySize.width, info.pixelArraySize.height,
                ImageFormat.RAW_SENSOR, 1)
            reader = openedReader
            openedReader.setOnImageAvailableListener(discardListener, handler)
            val openedSession = createSession(openedDevice, openedReader, handler) ?: return null
            session = openedSession

            var resultExp = 0L; var resultIso = 0
            var resultGains: List<Double>? = null
            val latch = CountDownLatch(1)
            val req = openedDevice.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE)
            req.addTarget(openedReader.surface)
            req.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
            openedSession.capture(req.build(), object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
                    val exp = result.get(CaptureResult.SENSOR_EXPOSURE_TIME)
                    val iso = result.get(CaptureResult.SENSOR_SENSITIVITY)
                    if (exp != null && exp > 0L) resultExp = exp
                    if (iso != null && iso > 0) resultIso = iso
                    result.get(CaptureResult.COLOR_CORRECTION_GAINS)?.let { g ->
                        val green = (g.greenEven + g.greenOdd) / 2.0
                        if (green > 0) resultGains = listOf(g.red / green, 1.0, g.blue / green)
                    }
                    latch.countDown()
                }
                override fun onCaptureFailed(s: CameraCaptureSession, r: CaptureRequest, f: CaptureFailure) {
                    latch.countDown()
                }
            }, handler)
            latch.await(3, TimeUnit.SECONDS)
            Thread.sleep(100)

            val exp = resultExp.coerceIn(bounds.exposureRange.lower, bounds.exposureRange.upper)
            val iso = resultIso.coerceIn(bounds.isoRange.lower, bounds.isoRange.upper)
            Log.d(TAG, "Metered exp=$exp iso=$iso wb=$resultGains")
            return ManualExposure(exp, iso, resultGains)
        } catch (e: Exception) {
            Log.e(TAG, "Metering failed", e)
            return null
        } finally {
            try { session?.close() } catch (_: Exception) {}
            try { reader?.close() } catch (_: Exception) {}
            try { device?.close() } catch (_: Exception) {}
            thread.quitSafely()
        }
    }

    fun captureRawFrames(
        context: Context,
        cameraId: String,
        count: Int,
        outputDir: File,
        info: RawSensorInfo,
        manualExposure: ManualExposure? = null
    ): List<String> {
        val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val cameraThread = HandlerThread("quadbayer-camera").apply { start() }
        val cameraHandler = Handler(cameraThread.looper)
        val ioExecutor = Executors.newSingleThreadExecutor()

        val paths = Collections.synchronizedList(mutableListOf<String>())
        val framesLatch = CountDownLatch(count)
        val frameIndex = AtomicInteger(0)

        var session: CameraCaptureSession? = null
        var reader: ImageReader? = null
        var device: CameraDevice? = null
        try {
            val w = info.pixelArraySize.width
            val h = info.pixelArraySize.height
            val openedDevice = openCamera(cameraManager, cameraId, cameraHandler) ?: return emptyList()
            device = openedDevice
            val openedReader = ImageReader.newInstance(w, h, ImageFormat.RAW_SENSOR, count.coerceAtMost(3))
            reader = openedReader

            openedReader.setOnImageAvailableListener({ rdr ->
                val image = rdr.acquireNextImage() ?: return@setOnImageAvailableListener
                val shorts = copyRawPixels(image)
                // Allocate the frame number when the image arrives, not when the write runs.
                val idx = frameIndex.getAndIncrement()
                val iw = image.width; val ih = image.height
                image.close()
                ioExecutor.execute {
                    try {
                        val file = File(outputDir, "frame_$idx.raw")
                        FileOutputStream(file).use { out ->
                            val hdr = ByteBuffer.allocate(HEADER_SIZE).order(ByteOrder.LITTLE_ENDIAN)
                            hdr.putInt(HEADER_MAGIC); hdr.putInt(iw); hdr.putInt(ih)
                            hdr.putInt(info.bitDepth); hdr.putInt(info.bayerPattern)
                            hdr.putInt(info.blackLevel[0]); hdr.putInt(info.blackLevel[1])
                            hdr.putInt(info.blackLevel[2]); hdr.putInt(info.blackLevel[3])
                            hdr.putInt(info.whiteLevel)
                            out.write(hdr.array())
                            val pb = ByteBuffer.allocate(shorts.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                            pb.asShortBuffer().put(shorts); out.write(pb.array())
                        }
                        paths.add(file.absolutePath)
                        Log.d(TAG, "Saved $idx: ${file.absolutePath} ($iw x $ih)")
                    } catch (e: Exception) {
                        Log.e(TAG, "Failed to save frame $idx", e)
                    } finally {
                        // Count only once the frame is on disk so the latch reflects real captures.
                        framesLatch.countDown()
                    }
                }
            }, cameraHandler)

            val openedSession = createSession(openedDevice, openedReader, cameraHandler) ?: return emptyList()
            session = openedSession

            for (i in 0 until count) {
                val req = openedDevice.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE)
                req.addTarget(openedReader.surface)
                req.set(CaptureRequest.CONTROL_CAPTURE_INTENT, CaptureRequest.CONTROL_CAPTURE_INTENT_STILL_CAPTURE)
                req.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY)

                if (manualExposure != null) {
                    req.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                    req.set(CaptureRequest.SENSOR_EXPOSURE_TIME, manualExposure.exposureTimeNs)
                    req.set(CaptureRequest.SENSOR_SENSITIVITY, manualExposure.iso)
                    Log.d(TAG, "Frame $i: manual exp=${manualExposure.exposureTimeNs} iso=${manualExposure.iso}")
                } else {
                    req.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                    if (i > 0) req.set(CaptureRequest.CONTROL_AE_LOCK, true)
                }

                openedSession.capture(req.build(), object : CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureFailed(s: CameraCaptureSession, r: CaptureRequest, f: CaptureFailure) {
                        Log.e(TAG, "Frame $i failed: ${f.reason}")
                    }
                }, cameraHandler)
                if (i < count - 1) Thread.sleep(300)
            }

            val allDone = framesLatch.await(TIMEOUT_SECONDS, TimeUnit.SECONDS)
            if (!allDone) Log.w(TAG, "Only ${paths.size}/$count frames captured")

            ioExecutor.shutdown()
            ioExecutor.awaitTermination(5, TimeUnit.SECONDS)
            return paths.toList()
        } catch (e: Exception) {
            Log.e(TAG, "RAW capture failed", e)
            ioExecutor.shutdown()
            ioExecutor.awaitTermination(5, TimeUnit.SECONDS)
            return paths.toList()
        } finally {
            try { session?.close() } catch (_: Exception) {}
            try { reader?.close() } catch (_: Exception) {}
            try { device?.close() } catch (_: Exception) {}
            ioExecutor.shutdown()
            cameraThread.quitSafely()
        }
    }

    // Claude: CameraX closes the camera asynchronously after unbindAll(), so the first attempts can hit "in use".
    /** Returns the pixels of the RAW_SENSOR [image], row after row without padding. */
    internal fun copyRawPixels(image: android.media.Image): ShortArray {
        val plane = image.planes[0]
        val buffer = plane.buffer.order(ByteOrder.LITTLE_ENDIAN)
        val shorts = ShortArray(image.width * image.height)
        // Claude: RAW_SENSOR rows are commonly padded — copy row by row honoring rowStride
        if (plane.pixelStride == 2) {
            for (row in 0 until image.height) {
                buffer.position(row * plane.rowStride)
                buffer.asShortBuffer().get(shorts, row * image.width, image.width)
            }
        } else {
            for (row in 0 until image.height) {
                val rowStart = row * plane.rowStride
                for (col in 0 until image.width) {
                    shorts[row * image.width + col] = buffer.getShort(rowStart + col * plane.pixelStride)
                }
            }
        }
        return shorts
    }

    internal fun openCamera(manager: CameraManager, cameraId: String, handler: Handler): CameraDevice? {
        repeat(5) { attempt ->
            openCameraOnce(manager, cameraId, handler)?.let { return it }
            Log.w(TAG, "openCamera attempt ${attempt + 1} failed")
            Thread.sleep(500)
        }
        return null
    }

    private fun openCameraOnce(manager: CameraManager, cameraId: String, handler: Handler): CameraDevice? {
        val latch = CountDownLatch(1)
        val device = AtomicReference<CameraDevice?>(null)
        val abandoned = AtomicBoolean(false)
        manager.openCamera(cameraId, object : CameraDevice.StateCallback() {
            override fun onOpened(d: CameraDevice) {
                device.set(d)
                latch.countDown()
                // Claude: opened after the wait gave up; nobody else will close it
                if (abandoned.get()) device.getAndSet(null)?.close()
            }
            override fun onDisconnected(d: CameraDevice) { d.close(); latch.countDown() }
            override fun onError(d: CameraDevice, e: Int) { d.close(); latch.countDown() }
        }, handler)
        if (latch.await(TIMEOUT_SECONDS, TimeUnit.SECONDS)) return device.get()
        abandoned.set(true)
        // Claude: whichever of this and onOpened takes the device out closes it, so it's closed exactly once
        device.getAndSet(null)?.close()
        return null
    }

    internal fun createSession(device: CameraDevice, reader: ImageReader, handler: Handler): CameraCaptureSession? {
        val latch = CountDownLatch(1)
        var session: CameraCaptureSession? = null
        device.createCaptureSession(listOf(reader.surface),
            object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) { session = s; latch.countDown() }
                override fun onConfigureFailed(s: CameraCaptureSession) { latch.countDown() }
            }, handler)
        return if (latch.await(TIMEOUT_SECONDS, TimeUnit.SECONDS)) session else null
    }

    fun readRawFile(path: String): RawFrame = java.io.RandomAccessFile(path, "r").use { file ->
        val size = file.length()
        if (size < HEADER_SIZE) {
            throw IllegalArgumentException("Truncated .raw file (header missing): $path ($size bytes)")
        }
        // Claude: mapped rather than read into a byte array, so only the pixels themselves land on the Java heap
        val data = file.channel.map(java.nio.channels.FileChannel.MapMode.READ_ONLY, 0, size).order(ByteOrder.LITTLE_ENDIAN)
        val magic = data.getInt()
        if (magic != HEADER_MAGIC) throw IllegalArgumentException("Invalid .raw file: $path")
        val width = data.getInt(); val height = data.getInt()
        val bitDepth = data.getInt(); val bayerPattern = data.getInt()
        val blackLevel = intArrayOf(data.getInt(), data.getInt(), data.getInt(), data.getInt())
        val whiteLevel = data.getInt()
        if (width <= 0 || height <= 0) {
            throw IllegalArgumentException("Invalid .raw dimensions ${width}x$height: $path")
        }
        val pixelCount = width * height
        val expectedSize = HEADER_SIZE + pixelCount * 2L
        if (size != expectedSize) {
            throw IllegalArgumentException(
                "Truncated .raw file: $path (expected $expectedSize bytes for ${width}x$height, got $size)"
            )
        }
        val pixels = ShortArray(pixelCount)
        data.position(HEADER_SIZE)
        data.asShortBuffer().get(pixels)
        RawFrame(width, height, bitDepth, bayerPattern, blackLevel, whiteLevel, pixels)
    }
}

data class SensorBounds(
    val exposureRange: Range<Long> = Range(1000L, 1000000000L),
    val isoRange: Range<Int> = Range(100, 3200)
)
