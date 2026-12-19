package com.kf7mxe.prescent.views

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.util.Log
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.media.ExifInterface
import android.view.Surface
import android.view.View
import android.widget.Toast
import android.view.ViewGroup
import android.widget.FrameLayout
import androidx.camera.camera2.interop.Camera2CameraControl
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.CaptureRequestOptions
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.reactive.core.Signal
import com.lightningkite.reactive.context.reactive
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.atan
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

@SuppressLint("UnsafeOptInUsageError")
actual fun ElementWriter.cameraView(
    shutterTrigger: Signal<Int>,
    onImagesCaptured: (List<String>) -> Unit,
    bracketCount: Signal<Int>,
    evOffset: Signal<Float>,
    isHdrMode: Signal<Boolean>,
    cameraLens: Signal<Int>,
    onCameraLabels: ((List<String>) -> Unit)?,
    isNightSight: Signal<Boolean>,
    nightSightFrameCount: Signal<Int>,
    nightSightCaptureTrigger: Signal<Int>,
    onNightSightCaptured: ((List<String>) -> Unit)?,
    isFocusStacking: Signal<Boolean>,
    focusStackFrameCount: Signal<Int>,
    focusStackCaptureTrigger: Signal<Int>,
    onFocusStackCaptured: ((List<String>) -> Unit)?,
    isSpatial: Signal<Boolean>,
    spatialCaptureTrigger: Signal<Int>,
    onSpatialCaptured: ((List<String>) -> Unit)?,
    isSphere3d: Signal<Boolean>,
    sphere3dTrigger: Signal<Int>,
    sphere3dProgress: Signal<Float>,
    sphere3dTooFast: Signal<Boolean>,
    onSphere3dCaptured: ((String, Float) -> Unit)?,
    onSphereOrientationUpdate: ((Pair<Float, Float>) -> Unit)?,
    onSphereFrameOrientation: ((Float, Float, Float) -> Unit)?,
    sphereTargets: Signal<List<SphereTarget>>,
    sphereFov: Signal<Pair<Float, Float>>,
    sphereAutoCapture: Signal<Boolean>,
    sphereGhostFrames: Signal<List<SphereGhostFrame>>,
    isQuadBayer: Signal<Boolean>,
    quadBayerFrameCount: Signal<Int>,
    quadBayerAlgorithm: Signal<QuadBayerAlgorithm>,
    quadBayerCaptureTrigger: Signal<Int>,
    quadBayerPipeToHdr: Signal<Boolean>,
    quadBayerPipeToNightSight: Signal<Boolean>,
    quadBayerSaveDng: Signal<Boolean>,
    quadBayerSmartSelection: Signal<Boolean>,
    onQuadBayerCaptured: ((List<String>) -> Unit)?
) {
    val androidContext = AndroidAppContext.applicationCtx
    val mainExecutor = ContextCompat.getMainExecutor(androidContext)
    val singleExecutor = Executors.newSingleThreadExecutor()
    val analysisExecutor = Executors.newSingleThreadExecutor()

    var cameraProvider: ProcessCameraProvider? = null
    var rotationListener: SensorEventListener? = null
    val sensorManager = androidContext.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    var viewDetached = false
    // Long-running capture/processing work; cancelled when the preview view detaches.
    val processingScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    fun submitAfterDelay(delayMs: Long, action: () -> Unit) {
        try {
            singleExecutor.execute {
                try {
                    Thread.sleep(delayMs)
                } catch (_: InterruptedException) {
                    return@execute
                }
                if (!viewDetached) mainExecutor.execute { action() }
            }
        } catch (_: java.util.concurrent.RejectedExecutionException) {
            // View already detached; drop the delayed work.
        }
    }

    val previewView = PreviewView(androidContext).apply {
        layoutParams = ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.MATCH_PARENT
        )
        addOnAttachStateChangeListener(object : android.view.View.OnAttachStateChangeListener {
            override fun onViewAttachedToWindow(v: android.view.View) {}
            override fun onViewDetachedFromWindow(v: android.view.View) {
                Log.d("CameraView", "PreviewView detached, cleaning up camera view")
                viewDetached = true
                processingScope.cancel()
                cameraProvider?.unbindAll()
                rotationListener?.let { sensorManager.unregisterListener(it) }
                rotationListener = null
                singleExecutor.shutdown()
                analysisExecutor.shutdown()
            }
        })
    }

    val ghostOverlay = GhostOverlayView(androidContext).apply {
        layoutParams = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            FrameLayout.LayoutParams.MATCH_PARENT
        )
    }

    val rootLayout = FrameLayout(androidContext).apply {
        layoutParams = ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.MATCH_PARENT
        )
        addView(previewView)
        addView(ghostOverlay)
    }

    val kiteContext = (this as ViewWriter).context
    val element = object : NativeElement(kiteContext) {
        override val native: View = rootLayout
    }
    this.write(element) {}

    // ── Rotation sensor for Photo Sphere guidance ───────────────────────
    var currentAzimuth = 0f
    var currentElevation = 0f
    var currentRoll = 0f
    var lastGhostFrames: List<SphereGhostFrame> = emptyList()
    var currentHfovDeg = 60f  // updated each time camera starts
    var currentVfovDeg = 45f
    // Photo Sphere auto-capture: fires the shutter once the camera is held steady on an uncovered target.
    var aimProgress = 0f
    var aimSinceNs = 0L
    var lastShotNs = 0L
    var lastSensorNs = 0L
    var lastSensorAz = 0f
    var lastSensorPitch = 0f
    var turnSpeedDegPerSec = 0f
    var singleShotBusy = false
    var autoCaptureStep: (Long) -> Unit = {}
    // Claude: read by the 3D sphere analyzer thread, so it gets one consistent (azimuth, pitch, roll) snapshot
    val latestOrientation = java.util.concurrent.atomic.AtomicReference(Triple(0f, 0f, 0f))
    val display = androidContext.getSystemService(Context.WINDOW_SERVICE).let { (it as android.view.WindowManager).defaultDisplay }
    try {
        // Game rotation vector uses gyro+accel only — no magnetometer drift in heading
        var rotationSensor = sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
        if (rotationSensor == null) rotationSensor = sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
        if (rotationSensor != null) {
            val listener = object : SensorEventListener {
                val R = FloatArray(9)
                val remappedR = FloatArray(9)
                override fun onSensorChanged(event: SensorEvent) {
                    SensorManager.getRotationMatrixFromVector(R, event.values)
                    // Remap sensor axes to display orientation
                    val rot = display.rotation
                    when (rot) {
                        Surface.ROTATION_90 -> SensorManager.remapCoordinateSystem(
                            R, SensorManager.AXIS_Y, SensorManager.AXIS_MINUS_X, remappedR)
                        Surface.ROTATION_270 -> SensorManager.remapCoordinateSystem(
                            R, SensorManager.AXIS_MINUS_Y, SensorManager.AXIS_X, remappedR)
                        Surface.ROTATION_180 -> SensorManager.remapCoordinateSystem(
                            R, SensorManager.AXIS_MINUS_X, SensorManager.AXIS_MINUS_Y, remappedR)
                        else -> System.arraycopy(R, 0, remappedR, 0, 9)
                    }
                    val camUp = -remappedR[8].toDouble()
                    val camEast = -remappedR[2].toDouble()
                    val camNorth = -remappedR[5].toDouble()
                    currentAzimuth = Math.toDegrees(Math.atan2(camEast, camNorth)).toFloat()
                    currentElevation = Math.toDegrees(Math.asin(camUp)).toFloat()
                    // Roll: how far the camera's right axis tilts out of the horizontal plane
                    // (east, up, north components of the device x axis).
                    val rightE = remappedR[0].toDouble(); val rightU = remappedR[6].toDouble(); val rightN = remappedR[3].toDouble()
                    val az = Math.toRadians(currentAzimuth.toDouble()); val el = Math.toRadians(currentElevation.toDouble())
                    val horizontalRight = rightE * Math.cos(az) - rightN * Math.sin(az)
                    val upAlongCameraUp = -(Math.sin(el) * Math.sin(az)) * rightE + Math.cos(el) * rightU - Math.sin(el) * Math.cos(az) * rightN
                    currentRoll = Math.toDegrees(Math.atan2(upAlongCameraUp, horizontalRight)).toFloat()
                    latestOrientation.set(Triple(currentAzimuth, currentElevation, currentRoll))
                    onSphereOrientationUpdate?.invoke(currentAzimuth to currentElevation)
                    autoCaptureStep(event.timestamp)
                    val tooFast = isSphere3d.value && sphere3dProgress.value > 0f && turnSpeedDegPerSec > 30f
                    if (tooFast != sphere3dTooFast.value) sphere3dTooFast.value = tooFast
                    ghostOverlay.update(lastGhostFrames, sphereTargets.value, aimProgress, currentAzimuth, currentElevation, currentRoll, display.rotation, sphereFov.value.first, sphereFov.value.second)
                }
                override fun onAccuracyChanged(sensor: Sensor, accuracy: Int) {}
            }
            rotationListener = listener
            sensorManager.registerListener(listener, rotationSensor, SensorManager.SENSOR_DELAY_GAME)
        }
    } catch (e: Exception) {
        Log.e("CameraView", "Rotation sensor init failed", e)
    }

    data class CameraEntry(
        val index: Int,
        val label: String,
        val isPhysical: Boolean = false,
        val logicalSelector: CameraSelector,
        val physicalCameraId: String? = null,
    )

    val cameras = mutableListOf<CameraEntry>()

    fun discoverLenses() {
        cameras.clear()
        val seenIds = mutableSetOf<String>()
        try {
            val cameraManager = androidContext.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            val logicalIds = cameraManager.cameraIdList.toList()
            Log.d("CameraView", "CameraManager logical IDs: $logicalIds")

            val logicalToPhysical = mutableMapOf<String, Set<String>>()
            for (logicalId in logicalIds) {
                try {
                    val chars = cameraManager.getCameraCharacteristics(logicalId)
                    val physicalIds = chars.physicalCameraIds
                    logicalToPhysical[logicalId] = physicalIds
                } catch (_: Exception) {
                    logicalToPhysical[logicalId] = emptySet()
                }
            }
            Log.d("CameraView", "Logical->Physical map: $logicalToPhysical")

            var nextIndex = 0

            for (logicalId in logicalIds) {
                if (logicalId in seenIds) continue
                try {
                    val chars = cameraManager.getCameraCharacteristics(logicalId)
                    val lensFacing = chars.get(CameraCharacteristics.LENS_FACING) ?: continue
                    val logicalSel = CameraSelector.Builder()
                        .addCameraFilter(CameraFilter { camerasList ->
                            camerasList.filter { Camera2CameraInfo.from(it).cameraId == logicalId }
                        }).build()
                    val label = when (lensFacing) {
                        CameraCharacteristics.LENS_FACING_BACK -> "Back"
                        CameraCharacteristics.LENS_FACING_FRONT -> "Front"
                        else -> "Cam"
                    }
                    cameras.add(CameraEntry(nextIndex, label, logicalSelector = logicalSel))
                    seenIds.add(logicalId); nextIndex++
                } catch (e: Exception) {
                    Log.e("CameraView", "Skipping logical camera $logicalId: ${e.message}")
                }
            }

            val physToLogical = mutableMapOf<String, String>()
            for ((logicalId, physicalIds) in logicalToPhysical) {
                for (physId in physicalIds) {
                    physToLogical[physId] = logicalId
                }
            }

            data class PhysInfo(val id: String, val focal: Float, val facing: Int)
            val allPhysicals = mutableListOf<PhysInfo>()
            for (physId in physToLogical.keys) {
                if (physId in seenIds) continue
                try {
                    val physChars = cameraManager.getCameraCharacteristics(physId)
                    val facing = physChars.get(CameraCharacteristics.LENS_FACING) ?: continue
                    val focal = physChars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
                        ?.firstOrNull() ?: 5.0f
                    allPhysicals.add(PhysInfo(physId, focal, facing))
                    seenIds.add(physId)
                } catch (_: Exception) {}
            }

            val backPhys = allPhysicals.filter { it.facing == CameraCharacteristics.LENS_FACING_BACK }.sortedBy { it.focal }
            val frontPhys = allPhysicals.filter { it.facing == CameraCharacteristics.LENS_FACING_FRONT }

            fun logicalSelectorFor(physId: String): CameraSelector? {
                val logicalId = physToLogical[physId] ?: return null
                val idx = logicalIds.indexOf(logicalId)
                if (idx < 0) return null
                return try {
                    CameraSelector.Builder()
                        .addCameraFilter(CameraFilter { cl ->
                            cl.filter { Camera2CameraInfo.from(it).cameraId == logicalId }
                        }).build()
                } catch (_: Exception) { null }
            }

            for ((idx, phys) in backPhys.withIndex()) {
                val suffix = when {
                    backPhys.size == 1 -> "Wide"
                    idx == 0 -> "Ultrawide"
                    idx == backPhys.lastIndex -> "Tele"
                    else -> "Cam ${idx + 1}"
                }
                val sel = logicalSelectorFor(phys.id) ?: continue
                cameras.add(CameraEntry(nextIndex, "Back $suffix",
                    isPhysical = true, logicalSelector = sel, physicalCameraId = phys.id))
                nextIndex++
            }
            for (phys in frontPhys) {
                val sel = logicalSelectorFor(phys.id) ?: continue
                cameras.add(CameraEntry(nextIndex, "Front Wide",
                    isPhysical = true, logicalSelector = sel, physicalCameraId = phys.id))
                nextIndex++
            }
        } catch (e: Exception) {
            Log.e("CameraView", "Lens discovery via CameraManager failed", e)
        }
        if (cameras.isEmpty()) {
            cameras.add(CameraEntry(0, "Back", logicalSelector = CameraSelector.DEFAULT_BACK_CAMERA))
            cameras.add(CameraEntry(1, "Front", logicalSelector = CameraSelector.DEFAULT_FRONT_CAMERA))
        }
        onCameraLabels?.invoke(cameras.map { it.label })
        Log.d("CameraView", "Discovered ${cameras.size} cameras: ${cameras.map { it.label }}")
    }
    discoverLenses()

    var imageCapture: ImageCapture? = null
    var currentCamera: Camera? = null
    var currentEntry: CameraEntry? = null
    var cameraPermissionGranted = ContextCompat.checkSelfPermission(androidContext, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED

    // ── 3D sphere recording ─────────────────────────────────────────────
    // Claude: the analyzer runs on its own thread; it owns the recorder, the main thread only starts it or asks it to stop.
    class Sphere3dRecorder(val dir: File) {
        val lines = StringBuilder()
        var count = 0
        var lastAz = Float.NaN
        var turned = 0f
        var firstAz = 0f
        @Volatile var stopRequested = false
    }
    val sphere3dRecorder = java.util.concurrent.atomic.AtomicReference<Sphere3dRecorder?>(null)
    // Claude: after the spin, ceiling and floor frames come from the same stream so all frames match in size
    val lastSphere3dDir = java.util.concurrent.atomic.AtomicReference<File?>(null)
    val grabFillFrame = java.util.concurrent.atomic.AtomicBoolean(false)

    fun setExposureLock(lock: Boolean) {
        val control = currentCamera?.cameraControl ?: return
        Camera2CameraControl.from(control).setCaptureRequestOptions(
            CaptureRequestOptions.Builder()
                .setCaptureRequestOption(CaptureRequest.CONTROL_AE_LOCK, lock)
                .setCaptureRequestOption(CaptureRequest.CONTROL_AWB_LOCK, lock)
                .build()
        )
    }

    fun saveUpright(image: ImageProxy, file: File) {
        val raw = image.toBitmap()
        val upright = if (image.imageInfo.rotationDegrees == 0) raw else Bitmap.createBitmap(
            raw, 0, 0, raw.width, raw.height,
            Matrix().apply { postRotate(image.imageInfo.rotationDegrees.toFloat()) }, true
        ).also { raw.recycle() }
        java.io.FileOutputStream(file).use { upright.compress(Bitmap.CompressFormat.JPEG, 85, it) }
        upright.recycle()
    }

    fun sphere3dAnalyze(image: ImageProxy) {
        image.use {
            val (az, pitch, roll) = latestOrientation.get()
            val rec = sphere3dRecorder.get()
            if (rec == null) {
                val dir = lastSphere3dDir.get()
                if (dir == null || !grabFillFrame.getAndSet(false)) return
                val file = File(dir, "fill_${System.currentTimeMillis()}.jpg")
                saveUpright(image, file)
                File(dir, "fill.txt").appendText("${file.name} $az $pitch $roll\n")
                mainExecutor.execute {
                    singleShotBusy = false
                    onSphereFrameOrientation?.invoke(az, pitch, roll)
                    onImagesCaptured(listOf(file.absolutePath))
                }
                return
            }
            if (!rec.stopRequested) {
                val step = if (rec.lastAz.isNaN()) Float.MAX_VALUE else abs(wrapDegrees(az - rec.lastAz))
                if (step < 0.75f) return
                if (rec.lastAz.isNaN()) rec.firstAz = az else rec.turned += step
                rec.lastAz = az
                val name = "%04d.jpg".format(rec.count++)
                saveUpright(image, File(rec.dir, name))
                rec.lines.append("$name $az $pitch $roll\n")
                val progress = rec.turned / 360f
                mainExecutor.execute { sphere3dProgress.value = progress.coerceAtMost(1f) }
                // A little past a full turn so the processor can close the loop
                if (rec.turned < 365f) return
            }
            sphere3dRecorder.set(null)
            File(rec.dir, "orientations.txt").writeText("fov $currentHfovDeg\n${rec.lines}")
            Log.d("CameraView", "3D sphere recorded ${rec.count} frames over ${rec.turned.toInt()}°")
            mainExecutor.execute {
                sphere3dProgress.value = 0f
                sphere3dTooFast.value = false
                if (rec.count >= 20) {
                    // Claude: exposure stays locked for the ceiling/floor frames; the sphere-target lock releases it when they're done
                    lastSphere3dDir.set(rec.dir)
                    onSphere3dCaptured?.invoke(rec.dir.absolutePath, rec.firstAz)
                } else {
                    setExposureLock(false)
                    Toast.makeText(androidContext, "Turn a full circle to make a 3D sphere", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    fun toggleSphere3dRecording() {
        val rec = sphere3dRecorder.get()
        if (rec != null) { rec.stopRequested = true; return }
        val root = File(androidContext.filesDir, "sphere3d")
        // Claude: a recording is ~100 MB of frames and only the result page that follows it reads them
        lastSphere3dDir.set(null)
        root.listFiles()?.forEach { it.deleteRecursively() }
        val dir = File(root, System.currentTimeMillis().toString()).also { it.mkdirs() }
        setExposureLock(true)
        sphere3dRecorder.set(Sphere3dRecorder(dir))
        Log.d("CameraView", "3D sphere recording started: $dir")
    }

    // ── Photo Sphere parallax meter (analysis thread) ───────────────────
    val parallaxMeter by lazy { ParallaxMeter() }
    val parallaxActive = java.util.concurrent.atomic.AtomicBoolean(false)
    val grabParallaxReference = java.util.concurrent.atomic.AtomicBoolean(false)
    var lastParallaxNs = 0L
    // Claude: written on the analysis thread, read by auto-capture on the sensor thread
    val lastParallax = java.util.concurrent.atomic.AtomicReference<ParallaxReading?>(null)

    fun parallaxAnalyze(image: ImageProxy) {
        image.use {
            val grab = grabParallaxReference.getAndSet(false)
            if (!grab && (!parallaxActive.get() || image.imageInfo.timestamp - lastParallaxNs < 100_000_000L)) return
            lastParallaxNs = image.imageInfo.timestamp
            val (az, pitch, roll) = latestOrientation.get()
            val rotation = image.imageInfo.rotationDegrees
            // Claude: the gyro axes follow the screen; turn them to follow the buffer, which is rotated by [rotation]
            val d = cameraAxes(az, pitch, roll)
            val axes = DoubleArray(9) { i ->
                val k = i % 3
                when (i / 3) {
                    0 -> when (rotation) { 90 -> d[3 + k]; 270 -> -d[3 + k]; 180 -> -d[k]; else -> d[k] }
                    1 -> when (rotation) { 90 -> -d[k]; 270 -> d[k]; 180 -> -d[3 + k]; else -> d[3 + k] }
                    else -> d[i]
                }
            }
            val plane = image.planes[0]
            val gray = org.opencv.core.Mat(image.height, image.width, org.opencv.core.CvType.CV_8UC1, plane.buffer, plane.rowStride.toLong())
            if (grab) {
                // Claude: no ghost frames yet means this is a sphere's first shot (or an ordinary photo); start over
                if (lastGhostFrames.isEmpty()) parallaxMeter.clear()
                parallaxMeter.addReference(gray, axes)
                // Claude: the reading belongs to this shot's view; clear it so the next target starts fresh
                lastParallax.getAndSet(null)?.let { p ->
                    Log.d("CameraView", "Parallax at shot: ${"%.2f".format(p.degrees)}°, focal ×${"%.3f".format(p.focalScale)}" +
                        (p.axis?.let { ", lens moved x ${"%.2f".format(it[0])}°, y ${"%.2f".format(it[1])}°, z ${"%.2f".format(it[2])}° (buffer axes)" } ?: ", no clear direction"))
                } ?: Log.d("CameraView", "Parallax at shot: no reading (${parallaxMeter.lastFailure})")
                Log.d("CameraView", "Parallax reference: ${parallaxMeter.lastReferenceAge} shots back")
            } else {
                val reading = parallaxMeter.measure(gray, axes, currentHfovDeg)
                lastParallax.set(reading)
                mainExecutor.execute { ghostOverlay.setParallax(reading, rotation) }
            }
            gray.release()
        }
    }

    fun startCamera(entry: CameraEntry) {
        currentEntry = entry
        if (!cameraPermissionGranted) {
            Log.d("CameraView", "Camera permission not granted; not binding")
            return
        }
        val provider = cameraProvider ?: return
        val lifecycleOwner = AndroidAppContext.activityCtx ?: return
        Log.d("CameraView", "startCamera: ${entry.label}")
        provider.unbindAll()

        val previewBuilder = Preview.Builder()
        val imageCaptureBuilder = ImageCapture.Builder()

        val displayRotation = AndroidAppContext.activityCtx?.windowManager?.defaultDisplay?.rotation ?: Surface.ROTATION_0
        previewBuilder.setTargetRotation(displayRotation)
        imageCaptureBuilder.setTargetRotation(displayRotation)

        // For physical cameras, set the physical camera ID via Camera2Interop
        if (entry.isPhysical && entry.physicalCameraId != null) {
            try {
                Camera2Interop.Extender(previewBuilder)
                    .setPhysicalCameraId(entry.physicalCameraId)
                Camera2Interop.Extender(imageCaptureBuilder)
                    .setPhysicalCameraId(entry.physicalCameraId)
                Log.d("CameraView", "Physical camera ID set on use cases: ${entry.physicalCameraId}")
            } catch (e: Exception) {
                Log.e("CameraView", "Could not set physical camera ID on use cases", e)
            }
        }

        val previewUseCase = previewBuilder.build().also {
            it.surfaceProvider = previewView.surfaceProvider
        }
        if (isSphere3d.value) {
            // Claude: 3D sphere mode records the analysis stream; still capture isn't used, and leaving it out
            // keeps the use-case combination within what every camera supports
            val analysisBuilder = ImageAnalysis.Builder()
                .setResolutionSelector(
                    androidx.camera.core.resolutionselector.ResolutionSelector.Builder().setResolutionStrategy(
                        androidx.camera.core.resolutionselector.ResolutionStrategy(
                            android.util.Size(1280, 960),
                            androidx.camera.core.resolutionselector.ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER
                        )
                    ).build()
                )
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .setTargetRotation(displayRotation)
            if (entry.isPhysical && entry.physicalCameraId != null) {
                Camera2Interop.Extender(analysisBuilder).setPhysicalCameraId(entry.physicalCameraId)
            }
            val analysis = analysisBuilder.build().also { it.setAnalyzer(analysisExecutor) { image -> sphere3dAnalyze(image) } }
            imageCapture = null
            currentCamera = provider.bindToLifecycle(lifecycleOwner, entry.logicalSelector, previewUseCase, analysis)
        } else {
            val imageCaptureUseCase = imageCaptureBuilder.build()
            imageCapture = imageCaptureUseCase
            // Claude: a small grayscale stream for the Photo Sphere parallax meter; it idles outside a sphere
            val meterBuilder = ImageAnalysis.Builder()
                .setResolutionSelector(
                    androidx.camera.core.resolutionselector.ResolutionSelector.Builder().setResolutionStrategy(
                        androidx.camera.core.resolutionselector.ResolutionStrategy(
                            android.util.Size(640, 480),
                            androidx.camera.core.resolutionselector.ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER
                        )
                    ).build()
                )
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            if (entry.isPhysical && entry.physicalCameraId != null) {
                Camera2Interop.Extender(meterBuilder).setPhysicalCameraId(entry.physicalCameraId)
            }
            val meterUseCase = meterBuilder.build().also { it.setAnalyzer(analysisExecutor) { image -> parallaxAnalyze(image) } }
            currentCamera = try {
                provider.bindToLifecycle(lifecycleOwner, entry.logicalSelector, previewUseCase, imageCaptureUseCase, meterUseCase)
            } catch (e: IllegalArgumentException) {
                Log.w("CameraView", "No room for the parallax meter stream on ${entry.label}: ${e.message}")
                provider.bindToLifecycle(lifecycleOwner, entry.logicalSelector, previewUseCase, imageCaptureUseCase)
            }
        }
        Log.d("CameraView", "Camera bound: ${entry.label}")

        // Read actual FOV from camera characteristics
        try {
            val cameraManager = androidContext.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            val camId = if (entry.isPhysical) entry.physicalCameraId
                else Camera2CameraInfo.from(currentCamera!!.cameraInfo).cameraId
            val chars = cameraManager.getCameraCharacteristics(camId!!)
            val focalLengths = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
            if (focalLengths != null && focalLengths.isNotEmpty()) {
                val focalMM = focalLengths[0].toDouble()
                // Sensor size is either physical or we estimate from active array
                var sensorW = 0.0; var sensorH = 0.0
                val physSize = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
                if (physSize != null) {
                    sensorW = physSize.width.toDouble()
                    sensorH = physSize.height.toDouble()
                } else {
                    // Fallback: estimate from active array size and typical 1.4µm pixel pitch
                    val activeSize = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
                    if (activeSize != null) {
                        val pixelPitchMM = 0.0014
                        sensorW = activeSize.width().toDouble() * pixelPitchMM
                        sensorH = activeSize.height().toDouble() * pixelPitchMM
                    }
                }
                if (sensorW > 0 && focalMM > 0) {
                    currentHfovDeg = Math.toDegrees(2.0 * atan(sensorW / (2.0 * focalMM))).toFloat()
                    currentVfovDeg = if (sensorH > 0) Math.toDegrees(2.0 * atan(sensorH / (2.0 * focalMM))).toFloat()
                    else currentHfovDeg * 0.75f
                }
                // Claude: keep the FOV calibrated by an in-progress sphere; a rebind would reset it to nominal
                if (sphereTargets.value.isEmpty()) sphereFov.value = currentHfovDeg to currentVfovDeg
                Log.d("CameraView", "FOV: ${currentHfovDeg.toInt()}°×${currentVfovDeg.toInt()}° from f=${focalMM}mm sensor=${"%.2f".format(sensorW)}mm×${"%.2f".format(sensorH)}mm")
            }
        } catch (e: Exception) {
            Log.d("CameraView", "FOV from characteristics failed (using default): ${e.message}")
        }
    }

    // Init camera provider asynchronously
    ProcessCameraProvider.getInstance(androidContext).apply {
        addListener({
            cameraProvider = get()
            val initialEntry = cameras.firstOrNull() ?: return@addListener
            startCamera(initialEntry)
        }, mainExecutor)
    }

    @Suppress("DEPRECATION")
    fun selectLens(index: Int) {
        val entry = cameras.getOrNull(index) ?: return
        Log.d("CameraView", "selectLens: $index ${entry.label}")
        startCamera(entry)
    }

    var lastLensIndex = -1
    reactive {
        val lensIdx = cameraLens()
        if (lensIdx != lastLensIndex) {
            lastLensIndex = lensIdx
            selectLens(lensIdx)
        }
    }

    // ── Camera permission ───────────────────────────────────────────────
    // Declared after startCamera so the grant callback can (re)bind the camera.
    if (!cameraPermissionGranted) {
        Log.d("CameraView", "Requesting camera permissions")
        AndroidAppContext.requestPermissions(Manifest.permission.CAMERA) { result ->
            Log.d("CameraView", "Permission result: ${result.accepted}")
            if (result.accepted) {
                cameraPermissionGranted = true
                startCamera(currentEntry ?: cameras.firstOrNull() ?: return@requestPermissions)
            }
        }
    }

    // Only one multi-frame capture chain may run at a time: they share the ImageCapture
    // use case and the exposure-compensation control, so interleaved chains mix frames.
    var captureChainActive = false

    fun captureSingleShot() {
        Log.d("CameraView", "captureSingleShot")
        // Claude: orientation is reported only once the frame is saved, so frames and orientations never drift apart
        var azimuth = currentAzimuth; var elevation = currentElevation; var roll = currentRoll
        val ic = imageCapture ?: return
        singleShotBusy = true
        val captureDir = File(androidContext.filesDir, "captures/${System.currentTimeMillis()}").also { it.mkdirs() }
        val file = File(captureDir, "shot.jpg")
        val outputOptions = ImageCapture.OutputFileOptions.Builder(file).build()
        ic.takePicture(
            outputOptions, mainExecutor,
            object : ImageCapture.OnImageSavedCallback {
                // Claude: the exposure starts after metering, ~150 ms after the trigger; the phone may have moved since
                override fun onCaptureStarted() {
                    azimuth = currentAzimuth; elevation = currentElevation; roll = currentRoll
                    grabParallaxReference.set(true)
                }
                override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                    Log.d("CameraView", "Single shot saved: ${file.absolutePath}")
                    singleShotBusy = false
                    onSphereFrameOrientation?.invoke(azimuth, elevation, roll)
                    onImagesCaptured(listOf(file.absolutePath))
                }
                override fun onError(exc: ImageCaptureException) {
                    Log.e("CameraView", "Single shot failed", exc)
                    singleShotBusy = false
                    onImagesCaptured(emptyList())
                }
            }
        )
    }

    autoCaptureStep = autoStep@{ nowNs ->
        if (lastSensorNs != 0L && nowNs > lastSensorNs) {
            val seconds = (nowNs - lastSensorNs) / 1e9f
            val instant = angleBetween(lastSensorAz, lastSensorPitch, currentAzimuth, currentElevation) / seconds
            turnSpeedDegPerSec = turnSpeedDegPerSec * 0.8f + instant * 0.2f
        }
        lastSensorNs = nowNs; lastSensorAz = currentAzimuth; lastSensorPitch = currentElevation

        val next = if (sphereAutoCapture.value) sphereTargets.value.filter { !it.captured }
            .minByOrNull { angleBetween(it.azimuth, it.pitch, currentAzimuth, currentElevation) } else null
        val aimed = next != null && !singleShotBusy && nowNs - lastShotNs > 1_000_000_000L &&
                angleBetween(next.azimuth, next.pitch, currentAzimuth, currentElevation) < 4f &&
                turnSpeedDegPerSec < 12f &&
                // Claude: hold while parallax is high; with no reading, don't block the sphere
                (lastParallax.get()?.degrees ?: 0f) < 0.8f
        if (!aimed) { aimSinceNs = 0L; aimProgress = 0f; return@autoStep }
        if (aimSinceNs == 0L) aimSinceNs = nowNs
        aimProgress = ((nowNs - aimSinceNs) / 500_000_000f).coerceAtMost(1f)
        if (aimProgress >= 1f) {
            lastShotNs = nowNs; aimSinceNs = 0L; aimProgress = 0f
            ghostOverlay.performHapticFeedback(android.view.HapticFeedbackConstants.CONTEXT_CLICK)
            if (isSphere3d.value) { singleShotBusy = true; grabFillFrame.set(true) } else captureSingleShot()
        }
    }


    fun captureBracket() {
        if (captureChainActive) {
            Log.w("CameraView", "Capture already in progress, ignoring bracket trigger")
            return
        }
        captureChainActive = true
        val count = bracketCount.value
        val offset = evOffset.value
        Log.d("CameraView", "captureBracket: count=$count, offset=$offset")
        val capturedFiles = mutableListOf<String>()
        val cameraInfo = currentCamera?.cameraInfo
        val step = cameraInfo?.exposureState?.exposureCompensationStep?.toFloat() ?: 1.0f
        val offsets = if (count <= 1) listOf(0f)
        else (0 until count).map { i -> -offset + (i * 2 * offset / (count - 1)) }
        val bracketDir = File(androidContext.filesDir, "brackets/${System.currentTimeMillis()}").also { it.mkdirs() }
        val control = currentCamera?.cameraControl
        var currentIdx = 0
        fun takeNext() {
            if (currentIdx >= offsets.size) {
                Log.d("CameraView", "Bracket sequence complete: $capturedFiles")
                control?.setExposureCompensationIndex(0)
                captureChainActive = false
                onImagesCaptured(capturedFiles)
                return
            }
            val offsetEv = offsets[currentIdx]
            val index = evIndex(offsetEv, step, cameraInfo?.exposureState?.exposureCompensationRange)
            val captureAction: () -> Unit = {
                val ic = imageCapture
                if (ic != null) {
                    val file = File(bracketDir, "shot_${currentIdx}.jpg")
                    val outputOptions = ImageCapture.OutputFileOptions.Builder(file).build()
                    ic.takePicture(
                        outputOptions, mainExecutor,
                        object : ImageCapture.OnImageSavedCallback {
                            override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                                capturedFiles.add(file.absolutePath)
                                currentIdx++; takeNext()
                            }
                            override fun onError(exc: ImageCaptureException) {
                                currentIdx++; takeNext()
                            }
                        }
                    )
                } else {
                    captureChainActive = false
                    onImagesCaptured(capturedFiles)
                }
            }
            if (control != null) {
                control.setExposureCompensationIndex(index).addListener(captureAction, mainExecutor)
            } else captureAction()
        }
        takeNext()
    }

    // ── Night Sight Multi-Frame Capture ─────────────────────────────────
    fun captureNightSightFrames(frameCount: Int, callback: (List<String>) -> Unit) {
        if (captureChainActive) {
            Log.w("CameraView", "Capture already in progress, ignoring night sight trigger")
            return
        }
        captureChainActive = true
        Log.d("CameraView", "Night sight capture: $frameCount frames")
        val capturedFiles = mutableListOf<String>()
        val control = currentCamera?.cameraControl
        val nsDir = File(androidContext.filesDir, "nightsight/${System.currentTimeMillis()}").also { it.mkdirs() }
        var currentIdx = 0

        fun takeNext() {
            if (currentIdx >= frameCount) {
                control?.setExposureCompensationIndex(0)
                Log.d("CameraView", "Night sight complete: $capturedFiles")
                captureChainActive = false
                callback(capturedFiles)
                return
            }
            val evTarget = 2.0f
            val step = currentCamera?.cameraInfo?.exposureState?.exposureCompensationStep?.toFloat() ?: 1.0f
            val index = evIndex(evTarget, step, currentCamera?.cameraInfo?.exposureState?.exposureCompensationRange)
            val captureAction: () -> Unit = {
                val ic = imageCapture
                if (ic != null) {
                    val file = File(nsDir, "frame_${currentIdx}.jpg")
                    val outputOptions = ImageCapture.OutputFileOptions.Builder(file).build()
                    ic.takePicture(
                        outputOptions, mainExecutor,
                        object : ImageCapture.OnImageSavedCallback {
                            override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                                capturedFiles.add(file.absolutePath)
                                currentIdx++
                                submitAfterDelay(150) { takeNext() }
                            }
                            override fun onError(exc: ImageCaptureException) {
                                currentIdx++; takeNext()
                            }
                        }
                    )
                } else {
                    captureChainActive = false
                    callback(capturedFiles)
                }
            }
            if (control != null) {
                control.setExposureCompensationIndex(index).addListener(captureAction, mainExecutor)
            } else captureAction()
        }
        takeNext()
    }

    // ── Focus Stack Multi-Frame Capture ─────────────────────────────────
    fun captureFocusStackFrames(frameCount: Int, callback: (List<String>) -> Unit) {
        if (captureChainActive) {
            Log.w("CameraView", "Capture already in progress, ignoring focus stack trigger")
            return
        }
        captureChainActive = true
        Log.d("CameraView", "Focus stack capture: $frameCount frames")
        val capturedFiles = mutableListOf<String>()
        val control = currentCamera?.cameraControl
        val fsDir = File(androidContext.filesDir, "focusstack/${System.currentTimeMillis()}").also { it.mkdirs() }
        var currentIdx = 0

        fun takeNext() {
            if (currentIdx >= frameCount) {
                control?.setExposureCompensationIndex(0)
                Log.d("CameraView", "Focus stack complete: $capturedFiles")
                captureChainActive = false
                callback(capturedFiles)
                return
            }
            val focusDistance = currentIdx.toFloat() / (frameCount - 1).coerceAtLeast(1)
            val captureAction: () -> Unit = {
                val ic = imageCapture
                if (ic != null) {
                    val file = File(fsDir, "frame_${currentIdx}.jpg")
                    val outputOptions = ImageCapture.OutputFileOptions.Builder(file).build()
                    ic.takePicture(
                        outputOptions, mainExecutor,
                        object : ImageCapture.OnImageSavedCallback {
                            override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                                capturedFiles.add(file.absolutePath)
                                currentIdx++
                                submitAfterDelay(150) { takeNext() }
                            }
                            override fun onError(exc: ImageCaptureException) {
                                currentIdx++; takeNext()
                            }
                        }
                    )
                } else {
                    captureChainActive = false
                    callback(capturedFiles)
                }
            }
            if (control != null) {
                try {
                    val camera2Control = Camera2CameraControl.from(control)
                    val options = CaptureRequestOptions.Builder()
                        .setCaptureRequestOption(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                        .setCaptureRequestOption(CaptureRequest.LENS_FOCUS_DISTANCE, focusDistance)
                        .build()
                    camera2Control.setCaptureRequestOptions(options).addListener(captureAction, mainExecutor)
                } catch (e: Exception) {
                    Log.e("CameraView", "Focus distance control not supported, capturing without focus change", e)
                    captureAction()
                }
            } else captureAction()
        }
        takeNext()
    }

    // ── Spatial / 3D Stereo Pair Capture ───────────────────────────────
    // Uses the same camera for both shots — stereo effect comes from natural
    // hand movement between captures (like Google Motion Photos).
    fun captureSpatialPair(callback: (List<String>) -> Unit) {
        if (captureChainActive) {
            Log.w("CameraView", "Capture already in progress, ignoring spatial trigger")
            return
        }
        captureChainActive = true
        Log.d("CameraView", "Spatial pair capture (same lens)")
        val capturedFiles = mutableListOf<String>()
        val spDir = File(androidContext.filesDir, "spatial/${System.currentTimeMillis()}").also { it.mkdirs() }
        var currentShot = 0
        val totalShots = 2

        fun captureShot() {
            val ic = imageCapture
            if (ic == null) {
                captureChainActive = false
                callback(capturedFiles)
                return
            }
            val label = if (currentShot == 0) "left" else "right"
            val file = File(spDir, "${label}.jpg")
            val outputOptions = ImageCapture.OutputFileOptions.Builder(file).build()
            ic.takePicture(
                outputOptions, mainExecutor,
                object : ImageCapture.OnImageSavedCallback {
                    override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                        capturedFiles.add(file.absolutePath)
                        onDone()
                    }
                    override fun onError(exc: ImageCaptureException) {
                        onDone()
                    }
                    fun onDone() {
                        currentShot++
                        if (currentShot >= totalShots) {
                            Log.d("CameraView", "Spatial pair complete: $capturedFiles")
                            captureChainActive = false
                            // A pair with a missing eye is useless to SpatialPage.
                            callback(if (capturedFiles.size == totalShots) capturedFiles else emptyList())
                        } else {
                            submitAfterDelay(300) { captureShot() }
                        }
                    }
                }
            )
        }
        captureShot()
    }

    // ── Quad Bayer RAW Capture ──────────────────────────────────────────
    var quadBayerCapturing = false
    fun captureQuadBayerFrames(callback: (List<String>) -> Unit) {
        if (quadBayerCapturing) {
            Log.w("CameraView", "Quad Bayer: already capturing, ignoring trigger")
            return
        }
        quadBayerCapturing = true
        val framesPerBracket = quadBayerFrameCount.value.coerceIn(1, 3)
        val pipeHdr = quadBayerPipeToHdr.value
        val pipeNight = quadBayerPipeToNightSight.value

        fun done(result: List<String>) {
            quadBayerCapturing = false
            callback(result)
        }

        val entry = currentEntry ?: run {
            Log.e("CameraView", "Quad Bayer: no current entry")
            done(emptyList()); return
        }
        val camManager = androidContext.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val cameraId = currentCamera?.let { QuadBayerEngine.getCameraId(it) }
            ?: entry.physicalCameraId
            ?: run {
            Log.e("CameraView", "Quad Bayer: no active camera")
            done(emptyList()); return
        }

        val info = QuadBayerEngine.detectRawCapability(camManager, cameraId)
        if (!info.supportsRaw) {
            Log.e("CameraView", "RAW not supported on camera $cameraId")
            Toast.makeText(androidContext, "RAW not supported on this camera", Toast.LENGTH_SHORT).show()
            done(emptyList()); return
        }

        Log.d("CameraView", "Quad Bayer capture: $framesPerBracket frames/bracket, sensor ${info.pixelArraySize}")
        cameraProvider?.unbindAll()

        processingScope.launch {
            try {
                if (pipeHdr && framesPerBracket >= 1) {
                    // ── HDR pipe: 3 brackets × N frames each ──
                    val bracketEVs = listOf(-2f, 0f, 2f)
                    val algo = quadBayerAlgorithm.value

                    val bounds = QuadBayerEngine.getSensorInfo(androidContext, cameraId)

                    withContext(Dispatchers.Main) {
                        Toast.makeText(androidContext, "Quad Bayer: metering scene...", Toast.LENGTH_SHORT).show()
                    }
                    val meter = QuadBayerEngine.measureAutoExposure(androidContext, cameraId, info, bounds)

                    if (meter == null) {
                        withContext(Dispatchers.Main) {
                            startCamera(entry)
                            Toast.makeText(androidContext, "Quad Bayer: metering failed", Toast.LENGTH_LONG).show()
                            done(emptyList())
                        }
                        return@launch
                    }

                    val bracketJpegs = mutableListOf<String>()
                    val totalBrackets = bracketEVs.size

                    withContext(Dispatchers.Main) {
                        Toast.makeText(androidContext, "Quad Bayer HDR: capturing $totalBrackets brackets...", Toast.LENGTH_SHORT).show()
                    }

                    for ((bi, ev) in bracketEVs.withIndex()) {
                        val ratio = Math.pow(2.0, ev.toDouble())
                        val targetExp = (meter.exposureTimeNs * ratio).toLong()
                            .coerceIn(bounds.exposureRange.lower, bounds.exposureRange.upper)
                        val targetIso = meter.iso.coerceIn(bounds.isoRange.lower, bounds.isoRange.upper)

                        val bracketDir = File(androidContext.cacheDir,
                            "quadbayer/${System.currentTimeMillis()}_bracket${bi}")
                            .also { it.mkdirs() }

                        val rawPaths = QuadBayerEngine.captureRawFrames(
                            androidContext, cameraId, framesPerBracket, bracketDir, info,
                            ManualExposure(targetExp, targetIso)
                        )

                        if (rawPaths.size < framesPerBracket) {
                            Log.w("CameraView", "Bracket $bi: only ${rawPaths.size}/$framesPerBracket frames")
                        }

                        if (rawPaths.isNotEmpty()) {
                            val result = processQuadBayer(rawPaths, QuadBayerOptions(algorithm = algo, saveDng = quadBayerSaveDng.value, smartSelection = quadBayerSmartSelection.value))
                            if (result != null) {
                                bracketJpegs.add(result)
                                withContext(Dispatchers.Main) {
                                    Toast.makeText(androidContext, "Quad Bayer HDR: bracket ${bi+1}/$totalBrackets done", Toast.LENGTH_SHORT).show()
                                }
                            }
                        }
                    }

                    Log.d("CameraView", "Quad Bayer HDR: bracketJpegs final size=${bracketJpegs.size} paths=${bracketJpegs}")
                    withContext(Dispatchers.Main) {
                        startCamera(entry)
                        if (bracketJpegs.size >= 2) {
                            Toast.makeText(androidContext, "Quad Bayer HDR: ${bracketJpegs.size} brackets ready", Toast.LENGTH_SHORT).show()
                            done(bracketJpegs)
                        } else {
                            Toast.makeText(androidContext, "Quad Bayer HDR: bracket capture failed (got ${bracketJpegs.size})", Toast.LENGTH_LONG).show()
                            done(emptyList())
                        }
                    }
                } else {
                    // ── Single bracket (no pipe): N frames, auto-exposure, merge into 1 JPEG ──
                    val outputDir = File(androidContext.cacheDir, "quadbayer/${System.currentTimeMillis()}")
                        .also { it.mkdirs() }

                    val rawPaths = QuadBayerEngine.captureRawFrames(
                        androidContext, cameraId, framesPerBracket, outputDir, info
                    )

                    if (rawPaths.isEmpty()) {
                        withContext(Dispatchers.Main) {
                            startCamera(entry)
                            Toast.makeText(androidContext, "RAW capture failed", Toast.LENGTH_SHORT).show()
                            done(emptyList())
                        }
                        return@launch
                    }

                    withContext(Dispatchers.Main) {
                        startCamera(entry)
                        Toast.makeText(androidContext, "Processing ${rawPaths.size} RAW frames...", Toast.LENGTH_SHORT).show()
                    }

                    try {
                        val algo = quadBayerAlgorithm.value

                        val saveDng = quadBayerSaveDng.value
                        val result = processQuadBayer(rawPaths, QuadBayerOptions(algorithm = algo, saveDng = saveDng, smartSelection = quadBayerSmartSelection.value))
                        // Decoding the full-size result and writing it to the gallery is heavy; keep it off the UI thread.
                        if (result != null && !pipeNight) {
                            withContext(Dispatchers.IO) {
                                val bitmap = BitmapFactory.decodeFile(result)
                                if (bitmap != null) {
                                    saveBayerToGallery(bitmap)
                                    if (saveDng) {
                                        try {
                                            val dngFile = File(outputDir, "merged.dng")
                                            if (dngFile.exists()) {
                                                saveDngToGallery(dngFile)
                                            }
                                        } catch (e: Exception) {
                                            Log.e("CameraView", "DNG gallery save failed", e)
                                        }
                                    }
                                    bitmap.recycle()
                                }
                            }
                        }
                        withContext(Dispatchers.Main) {
                            if (result != null) {
                                done(listOf(result))
                            } else {
                                Toast.makeText(androidContext, "Quad Bayer processing failed", Toast.LENGTH_LONG).show()
                                done(emptyList())
                            }
                        }
                    } catch (e: Exception) {
                        Log.e("CameraView", "Quad Bayer processing crash", e)
                        withContext(Dispatchers.Main) {
                            Toast.makeText(androidContext, "Quad Bayer error: ${e.message}", Toast.LENGTH_LONG).show()
                            done(emptyList())
                        }
                    }
                }
            } catch (e: Exception) {
                Log.e("CameraView", "Quad Bayer capture failed", e)
                withContext(Dispatchers.Main) {
                    startCamera(entry)
                    Toast.makeText(androidContext, "Quad Bayer error: ${e.message}", Toast.LENGTH_LONG).show()
                    done(emptyList())
                }
            }
        }
    }

    // ── Lock exposure and white balance while a sphere is in progress ───
    // Claude: otherwise each frame is metered separately and the stitched sphere shows visible seams.
    var exposureLocked = false
    reactive {
        val lock = sphereTargets().isNotEmpty()
        if (lock == exposureLocked) return@reactive
        val control = currentCamera?.cameraControl ?: return@reactive
        exposureLocked = lock
        Camera2CameraControl.from(control).setCaptureRequestOptions(
            CaptureRequestOptions.Builder()
                .setCaptureRequestOption(CaptureRequest.CONTROL_AE_LOCK, lock)
                .setCaptureRequestOption(CaptureRequest.CONTROL_AWB_LOCK, lock)
                .build()
        )
    }

    // ── Sphere ghost frames sync & overlay update ───────────────────────
    reactive {
        lastGhostFrames = sphereGhostFrames()
        val meterOn = sphereTargets().isNotEmpty() && !isSphere3d()
        parallaxActive.set(meterOn)
        if (!meterOn) ghostOverlay.setParallax(null, 0)
        ghostOverlay.update(lastGhostFrames, sphereTargets(), aimProgress, currentAzimuth, currentElevation, currentRoll, display.rotation, sphereFov().first, sphereFov().second)
    }

    // ── Shutter trigger observer ────────────────────────────────────────
    var isInitialRun = true
    reactive {
        shutterTrigger()
        if (isInitialRun) { isInitialRun = false; return@reactive }
        Log.d("CameraView", "Shutter trigger received")
        if (isQuadBayer()) {
            Log.d("CameraView", "Quad Bayer mode — handled via quadBayerCaptureTrigger")
        } else if (isSpatial()) {
            Log.d("CameraView", "Spatial mode — handled via spatialCaptureTrigger")
        } else if (isSphere3d()) {
            Log.d("CameraView", "3D sphere mode — handled via sphere3dTrigger")
        } else if (isNightSight()) {
            Log.d("CameraView", "Night sight mode — handled via nightSightCaptureTrigger")
        } else if (isFocusStacking()) {
            Log.d("CameraView", "Focus stack mode — handled via focusStackCaptureTrigger")
        } else if (isHdrMode.value) {
            captureBracket()
        } else {
            captureSingleShot()
        }
    }

    // ── Night sight capture trigger observer ────────────────────────────
    var nsInitial = true
    reactive {
        nightSightCaptureTrigger()
        if (nsInitial) { nsInitial = false; return@reactive }
        if (isNightSight()) {
            captureNightSightFrames(nightSightFrameCount.value) { frames ->
                onNightSightCaptured?.invoke(frames)
            }
        }
    }

    // ── Focus stack capture trigger observer ────────────────────────────
    var fsInitial = true
    reactive {
        focusStackCaptureTrigger()
        if (fsInitial) { fsInitial = false; return@reactive }
        if (isFocusStacking()) {
            captureFocusStackFrames(focusStackFrameCount.value) { frames ->
                onFocusStackCaptured?.invoke(frames)
            }
        }
    }

    // ── Spatial capture trigger observer ────────────────────────────────
    var spInitial = true
    reactive {
        spatialCaptureTrigger()
        if (spInitial) { spInitial = false; return@reactive }
        if (isSpatial()) {
            captureSpatialPair { frames ->
                onSpatialCaptured?.invoke(frames)
            }
        }
    }

    // ── 3D sphere: rebind with the analysis stream, start/stop recording ─
    var lastSphere3d = isSphere3d.value
    reactive {
        val on = isSphere3d()
        if (on == lastSphere3d) return@reactive
        lastSphere3d = on
        sphere3dRecorder.getAndSet(null)?.let { setExposureLock(false); sphere3dProgress.value = 0f }
        startCamera(currentEntry ?: return@reactive)
    }
    var s3Initial = true
    reactive {
        sphere3dTrigger()
        if (s3Initial) { s3Initial = false; return@reactive }
        if (!isSphere3d()) return@reactive
        if (sphereTargets.value.isNotEmpty()) { singleShotBusy = true; grabFillFrame.set(true) }
        else toggleSphere3dRecording()
    }

    // ── Quad Bayer capture trigger observer ────────────────────────────
    var qbInitial = true
    reactive {
        quadBayerCaptureTrigger()
        if (qbInitial) { qbInitial = false; return@reactive }
        if (isQuadBayer()) {
            captureQuadBayerFrames { frames ->
                onQuadBayerCaptured?.invoke(frames)
            }
        }
    }
}

    private class GhostOverlayView(context: Context) : View(context) {
        private var fovHorizontal: Float = 60f
        private var fovVertical: Float = 45f
        private var frames: List<SphereGhostFrame> = emptyList()
        private var targets: List<SphereTarget> = emptyList()
        private var aimProgress: Float = 0f
        private var currentAzimuth: Float = 0f
        private var currentPitch: Float = 0f
        private var currentRoll: Float = 0f
        private var displayRotation: Int = Surface.ROTATION_0
        private val bitmapCache = mutableMapOf<String, Bitmap?>()
        private val failedPaths = mutableSetOf<String>()
        private val decodeExecutor = Executors.newSingleThreadExecutor()
        private var scheduledPaths = emptySet<String>()
        private val density = resources.displayMetrics.density
        private val ghostPaint = Paint().apply { isFilterBitmap = true; alpha = 90 }
        private val outlinePaint = Paint().apply {
            color = 0x8800DD66.toInt(); style = Paint.Style.STROKE; strokeWidth = 2 * density; isAntiAlias = true
        }
        private val ringPaint = Paint().apply {
            color = 0xCCFFFFFF.toInt(); style = Paint.Style.STROKE; strokeWidth = 3 * density; isAntiAlias = true
        }
        private val nextPaint = Paint().apply {
            color = 0xFFFFD000.toInt(); style = Paint.Style.STROKE; strokeWidth = 4 * density; isAntiAlias = true
        }
        private val donePaint = Paint().apply { color = 0xAA00DD66.toInt(); style = Paint.Style.FILL; isAntiAlias = true }
        private val arrowPaint = Paint().apply { color = 0xFFFFD000.toInt(); style = Paint.Style.FILL; isAntiAlias = true }
        private val progressPaint = Paint().apply {
            color = 0xFF00DD66.toInt(); style = Paint.Style.STROKE; strokeWidth = 5 * density; isAntiAlias = true
        }
        private val corners = FloatArray(8)
        private val bitmapCorners = FloatArray(8)
        private val screenPoint = FloatArray(2)
        private val matrix = Matrix()

        /** Smoothed parallax in degrees, or `null` for no reading. */
        private var parallax: Float? = null
        /** Smoothed lens movement along the screen's right, down and viewing axes, or `null` when the direction is unclear. */
        private var parallaxAxis: FloatArray? = null
        private val meterPaint = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 4 * density; strokeCap = Paint.Cap.ROUND; isAntiAlias = true }
        private val meterTextPaint = Paint().apply { textSize = 14 * density; textAlign = Paint.Align.CENTER; isAntiAlias = true; setShadowLayer(3 * density, 0f, 0f, 0xFF000000.toInt()) }

        init { setWillNotDraw(false) }

        /** Shows the parallax meter [reading], measured on a frame rotated [rotationDegrees] from the screen. */
        fun setParallax(reading: ParallaxReading?, rotationDegrees: Int) {
            if (reading == null) { parallax = null; parallaxAxis = null; invalidate(); return }
            parallax = parallax?.let { it * 0.6f + reading.degrees * 0.4f } ?: reading.degrees
            val axis = reading.axis?.let { (bx, by, bz) ->
                when (rotationDegrees) {
                    90 -> floatArrayOf(-by, bx, bz)
                    270 -> floatArrayOf(by, -bx, bz)
                    180 -> floatArrayOf(-bx, -by, bz)
                    else -> floatArrayOf(bx, by, bz)
                }
            }
            val old = parallaxAxis
            parallaxAxis = if (axis == null || old == null) axis else FloatArray(3) { old[it] * 0.6f + axis[it] * 0.4f }
            invalidate()
        }

        override fun onDetachedFromWindow() {
            super.onDetachedFromWindow()
            decodeExecutor.shutdown()
            synchronized(bitmapCache) {
                bitmapCache.values.forEach { it?.recycle() }
                bitmapCache.clear()
            }
        }

        fun update(
            frames: List<SphereGhostFrame>, targets: List<SphereTarget>, aimProgress: Float,
            curAz: Float, curPitch: Float, curRoll: Float, displayRot: Int,
            hfov: Float = fovHorizontal, vfov: Float = fovVertical
        ) {
            this.frames = frames
            this.targets = targets
            this.aimProgress = aimProgress
            this.currentAzimuth = curAz
            this.currentPitch = curPitch
            this.currentRoll = curRoll
            this.displayRotation = displayRot
            this.fovHorizontal = hfov
            this.fovVertical = vfov
            val currentPaths = frames.mapTo(mutableSetOf()) { it.path }
            // Drop (and recycle) ghosts that belong to a previous capture session.
            synchronized(bitmapCache) {
                for (path in bitmapCache.keys.filter { it !in currentPaths }) {
                    bitmapCache.remove(path)?.recycle()
                    failedPaths.remove(path)
                }
            }
            if (currentPaths.isEmpty()) {
                synchronized(bitmapCache) {
                    bitmapCache.values.forEach { it?.recycle() }
                    bitmapCache.clear()
                    failedPaths.clear()
                }
                scheduledPaths = emptySet()
            } else if (currentPaths != scheduledPaths) {
                // Decode new frames off the UI thread; onDraw only reads what's ready.
                val toDecode = synchronized(bitmapCache) {
                    currentPaths.filter { it !in bitmapCache && it !in failedPaths }
                }
                scheduledPaths = currentPaths
                if (toDecode.isNotEmpty() && !decodeExecutor.isShutdown) {
                    decodeExecutor.execute {
                        for (path in toDecode) {
                            if (path in scheduledPaths) decodeGhost(path)
                        }
                        postInvalidate()
                    }
                }
            }
            invalidate()
        }

        private fun decodeGhost(path: String) {
            try {
                val o = BitmapFactory.Options().apply { inSampleSize = 4 }
                val raw = BitmapFactory.decodeFile(path, o) ?: run {
                    synchronized(bitmapCache) { failedPaths.add(path) }
                    return
                }
                val degrees = when (ExifInterface(path).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)) {
                    ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                    ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                    ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                    else -> 0f
                }
                val result = if (degrees == 0f) raw else {
                    Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, Matrix().apply { postRotate(degrees) }, true)
                        .also { raw.recycle() }
                }
                synchronized(bitmapCache) { bitmapCache[path] = result }
            } catch (e: Exception) {
                synchronized(bitmapCache) { failedPaths.add(path) }
            }
        }

        // Camera axes for a view direction, as (east, up, north) vectors. Roll turns right/down about the viewing axis.
        private fun forward(az: Float, pitch: Float, out: FloatArray) {
            val a = Math.toRadians(az.toDouble()); val p = Math.toRadians(pitch.toDouble())
            out[0] = (sin(a) * cos(p)).toFloat(); out[1] = sin(p).toFloat(); out[2] = (cos(a) * cos(p)).toFloat()
        }
        private fun rightAndDown(az: Float, pitch: Float, roll: Float, right: FloatArray, down: FloatArray) {
            val a = Math.toRadians(az.toDouble()); val p = Math.toRadians(pitch.toDouble()); val r = Math.toRadians(roll.toDouble())
            val r0 = floatArrayOf(cos(a).toFloat(), 0f, -sin(a).toFloat())
            val d0 = floatArrayOf((sin(p) * sin(a)).toFloat(), -cos(p).toFloat(), (sin(p) * cos(a)).toFloat())
            val c = cos(r).toFloat(); val s = sin(r).toFloat()
            for (k in 0..2) { right[k] = c * r0[k] - s * d0[k]; down[k] = c * d0[k] + s * r0[k] }
        }
        private fun dot(a: FloatArray, b: FloatArray) = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val w = width.toFloat()
            val h = height.toFloat()
            if (w == 0f || h == 0f) return

            val fovH: Float
            val fovV: Float
            when (displayRotation) {
                Surface.ROTATION_90, Surface.ROTATION_270 -> { fovH = fovVertical; fovV = fovHorizontal }
                else -> { fovH = fovHorizontal; fovV = fovVertical }
            }
            val tanH = tan(Math.toRadians(fovH / 2.0)).toFloat()
            val tanV = tan(Math.toRadians(fovV / 2.0)).toFloat()

            // Claude: PreviewView scales the 4:3 image to cover the screen and crops the rest, so the
            // screen shows less than the full FOV and one scale applies to both axes.
            val pixelsPerTan = maxOf(w / (2f * tanH), h / (2f * tanV))

            val camF = FloatArray(3); val camR = FloatArray(3); val camD = FloatArray(3)
            forward(currentAzimuth, currentPitch, camF); rightAndDown(currentAzimuth, currentPitch, currentRoll, camR, camD)

            // Projects world direction v onto the screen; false if it's behind the camera.
            fun project(v: FloatArray, out: FloatArray): Boolean {
                val z = dot(v, camF)
                if (z <= 0.05f) return false
                out[0] = w / 2f + (dot(v, camR) / z) * pixelsPerTan
                out[1] = h / 2f + (dot(v, camD) / z) * pixelsPerTan
                return true
            }

            // Earlier frames, drawn where they really sit in the current view
            val fF = FloatArray(3); val fR = FloatArray(3); val fD = FloatArray(3); val v = FloatArray(3)
            for (frame in frames) {
                val bmp = synchronized(bitmapCache) { bitmapCache[frame.path] } ?: continue
                forward(frame.azimuth, frame.pitch, fF); rightAndDown(frame.azimuth, frame.pitch, frame.roll, fR, fD)
                var visible = true
                var i = 0
                for ((sx, sy) in listOf(-1 to -1, 1 to -1, 1 to 1, -1 to 1)) {
                    for (k in 0..2) v[k] = fF[k] + sx * tanH * fR[k] + sy * tanV * fD[k]
                    if (!project(v, screenPoint)) { visible = false; break }
                    corners[i++] = screenPoint[0]; corners[i++] = screenPoint[1]
                }
                if (!visible) continue
                val bw = bmp.width.toFloat(); val bh = bmp.height.toFloat()
                bitmapCorners[0] = 0f; bitmapCorners[1] = 0f; bitmapCorners[2] = bw; bitmapCorners[3] = 0f
                bitmapCorners[4] = bw; bitmapCorners[5] = bh; bitmapCorners[6] = 0f; bitmapCorners[7] = bh
                matrix.setPolyToPoly(bitmapCorners, 0, corners, 0, 4)
                canvas.drawBitmap(bmp, matrix, ghostPaint)
                for (k in 0..3) {
                    val n = (k + 1) % 4
                    canvas.drawLine(corners[k * 2], corners[k * 2 + 1], corners[n * 2], corners[n * 2 + 1], outlinePaint)
                }
            }

            if (targets.isEmpty()) return
            val nextTarget = targets.filter { !it.captured }
                .minByOrNull { angleBetween(it.azimuth, it.pitch, currentAzimuth, currentPitch) }

            for (t in targets) {
                forward(t.azimuth, t.pitch, v)
                if (!project(v, screenPoint)) continue
                val x = screenPoint[0]; val y = screenPoint[1]
                if (x < -30 * density || x > w + 30 * density || y < -30 * density || y > h + 30 * density) continue
                when {
                    t.captured -> canvas.drawCircle(x, y, 6 * density, donePaint)
                    t === nextTarget -> canvas.drawCircle(x, y, 20 * density, nextPaint)
                    else -> canvas.drawCircle(x, y, 12 * density, ringPaint)
                }
            }

            // Arrow at the screen edge toward the next target when it's out of view
            if (nextTarget != null) {
                forward(nextTarget.azimuth, nextTarget.pitch, v)
                val onScreen = project(v, screenPoint) &&
                        screenPoint[0] in 0f..w && screenPoint[1] in 0f..h
                if (!onScreen) {
                    val angle = Math.atan2(dot(v, camD).toDouble(), dot(v, camR).toDouble())
                    val radius = minOf(w, h) * 0.38f
                    val ax = w / 2f + (cos(angle) * radius).toFloat()
                    val ay = h / 2f + (sin(angle) * radius).toFloat()
                    val size = 16 * density
                    val path = android.graphics.Path()
                    path.moveTo(ax + (cos(angle) * size).toFloat(), ay + (sin(angle) * size).toFloat())
                    path.lineTo(ax + (cos(angle + 2.5) * size).toFloat(), ay + (sin(angle + 2.5) * size).toFloat())
                    path.lineTo(ax + (cos(angle - 2.5) * size).toFloat(), ay + (sin(angle - 2.5) * size).toFloat())
                    path.close()
                    canvas.drawPath(path, arrowPaint)
                }
            }

            // Aiming reticle in the centre, filling as the camera is held steady on a target
            val r = 22 * density
            canvas.drawCircle(w / 2f, h / 2f, r, ringPaint)
            if (aimProgress > 0f) {
                canvas.drawArc(w / 2f - r, h / 2f - r, w / 2f + r, h / 2f + r, -90f, 360f * aimProgress, false, progressPaint)
            }

            // Parallax meter: an arrow from the reticle shows which way to move the phone back, the ring toward/away
            val total = parallax ?: return
            val (px, py, pz) = parallaxAxis ?: floatArrayOf(0f, 0f, 0f)
            val color = when {
                total < 0.3f -> 0xFF00DD66.toInt()
                total < 0.8f -> 0xFFFFD000.toInt()
                else -> 0xFFFF4040.toInt()
            }
            meterPaint.color = color; meterTextPaint.color = color
            val perDegree = 150 * density
            val maxLen = minOf(w, h) * 0.4f
            val sideways = sqrt(px * px + py * py)
            val len = minOf(sideways * perDegree, maxLen); val lz = minOf(abs(pz) * perDegree, maxLen)
            val cx = w / 2f; val cy = h / 2f
            if (len > 1f) {
                // Claude: the arrow points opposite to where the lens drifted, i.e. the way to move it back
                val ux = -px / sideways; val uy = -py / sideways
                val tipX = cx + ux * (r + len); val tipY = cy + uy * (r + len)
                canvas.drawLine(cx + ux * r, cy + uy * r, tipX, tipY, meterPaint)
                val head = 10 * density
                canvas.drawLine(tipX, tipY, tipX - head * (ux - uy * 0.6f), tipY - head * (uy + ux * 0.6f), meterPaint)
                canvas.drawLine(tipX, tipY, tipX - head * (ux + uy * 0.6f), tipY - head * (uy - ux * 0.6f), meterPaint)
            }
            if (lz > 1f) canvas.drawCircle(cx, cy, r + lz, meterPaint)
            // Claude: with no clear direction, the reticle itself takes the colour so the size is still visible
            if (parallaxAxis == null) canvas.drawCircle(cx, cy, r + 4 * density, meterPaint)
            // Claude: positive z means the lens moved toward the scene
            val zHint = when {
                parallaxAxis == null || abs(pz) < 0.5f * sideways -> ""
                pz > 0 -> " · pull back"
                else -> " · push forward"
            }
            canvas.drawText("Parallax ${"%.1f".format(total)}°$zHint", cx, cy + r + maxOf(len, lz) + 24 * density, meterTextPaint)
        }
    }

/** Returns the exposure-compensation index closest to [ev], clamped to what the camera supports ([range] `null` means unknown). */
private fun evIndex(ev: Float, step: Float, range: android.util.Range<Int>?): Int {
    if (step == 0f) return 0
    val index = Math.round(ev / step)
    return if (range == null) index else index.coerceIn(range.lower, range.upper)
}
