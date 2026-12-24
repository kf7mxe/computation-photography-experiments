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
import android.graphics.Path
import android.graphics.Rect
import android.graphics.RectF
import android.media.ExifInterface
import android.view.Surface
import android.view.View
import com.kf7mxe.prescent.utils.deviceRotation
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
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.atan
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

private const val SLIDE_FOR_SECOND_SHOT = "Now slide the phone about 6 cm to the right, keeping it level and aimed at the same spot, then press again"

// Claude: saving photos and deleting old captures must outlive the camera view, which goes as soon as the user leaves
private val appScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

// Claude: one photo is processed at a time, across camera views too; each can need several hundred MB
private val photoQueue = Mutex()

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
    spatialHint: Signal<String?>,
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
    nightSky: NightSkyCapture?,
    extra: ExtraCapture?,
    photo: PhotoOptions?,
    isQuadBayer: Signal<Boolean>,
    quadBayerFrameCount: Signal<Int>,
    quadBayerAlgorithm: Signal<QuadBayerAlgorithm>,
    quadBayerCaptureTrigger: Signal<Int>,
    quadBayerPipeToHdr: Signal<Boolean>,
    quadBayerPipeToNightSight: Signal<Boolean>,
    quadBayerSaveDng: Signal<Boolean>,
    quadBayerSmartSelection: Signal<Boolean>,
    onQuadBayerCaptured: ((List<String>) -> Unit)?,
    pro: ProControls?,
    timelapse: TimelapseCapture?,
    photoRaw: Signal<Boolean>,
) {
    val androidContext = AndroidAppContext.applicationCtx
    val mainExecutor = ContextCompat.getMainExecutor(androidContext)
    val singleExecutor = Executors.newSingleThreadExecutor()
    val analysisExecutor = Executors.newSingleThreadExecutor()

    var cameraProvider: ProcessCameraProvider? = null
    var rotationListener: SensorEventListener? = null
    val sensorManager = androidContext.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    // Claude: records only in the modes that measure shake (HDR, Night, Photo with deblur)
    val gyro = GyroRecorder(sensorManager)
    var viewDetached = false
    // Long-running capture work; cancelled when the preview view detaches.
    val processingScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    val kiteContext = (this as ViewWriter).context
    // Only one multi-frame capture chain may run at a time: they share the ImageCapture
    // use case and the exposure-compensation control, so interleaved chains mix frames.
    var captureChainActive = false
    // Claude: true while a RAW, astro, spatial or Quad Bayer capture has the camera through Camera2; CameraX must stay off it
    var camera2Busy = false
    var boundUseCases = emptyArray<UseCase>()
    // Claude: unbindAll() would also stop the camera of the other activity when another app asked for a photo
    fun unbindOwn() {
        cameraProvider?.unbind(*boundUseCases)
        boundUseCases = emptyArray()
    }

    // Claude: the sensors run only while the activity is in front; the gyroscope at full rate drains the battery
    var rotationSensor: Sensor? = null
    var rotationOn = false
    var activityResumed = false
    var gyroWanted = false
    fun updateSensors() {
        val on = activityResumed && !viewDetached
        val listener = rotationListener
        if (listener != null && on != rotationOn) {
            if (on) sensorManager.registerListener(listener, rotationSensor, SensorManager.SENSOR_DELAY_GAME)
            else sensorManager.unregisterListener(listener)
            rotationOn = on
        }
        gyro.running = on && gyroWanted
    }
    val lifecycleObserver = androidx.lifecycle.LifecycleEventObserver { _, event ->
        activityResumed = event.targetState.isAtLeast(androidx.lifecycle.Lifecycle.State.RESUMED)
        updateSensors()
    }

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
            // Claude: the camera keeps one portrait layout and turns its icons instead, like the stock camera app.
            // Android 16 ignores this lock on tablets and foldables (600dp and wider), which then get the same layout stretched.
            override fun onViewAttachedToWindow(v: android.view.View) {
                cameraOpen = true
                kiteContext.activityOrNull?.requestedOrientation = android.content.pm.ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
            }
            override fun onViewDetachedFromWindow(v: android.view.View) {
                cameraOpen = false
                kiteContext.activityOrNull?.requestedOrientation = android.content.pm.ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
                Log.d("CameraView", "PreviewView detached, cleaning up camera view")
                viewDetached = true
                processingScope.cancel()
                unbindOwn()
                captureProgress.value = null
                captureChainActive = false
                updateSensors()
                kiteContext.activityOrNull?.lifecycle?.removeObserver(lifecycleObserver)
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

    val gridView = GridLevelView(androidContext).apply {
        layoutParams = FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT)
    }
    val aidsView = ExposureAidsView(androidContext).apply {
        layoutParams = FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT)
    }
    val ringSize = (72 * androidContext.resources.displayMetrics.density).toInt()
    val focusRing = View(androidContext).apply {
        layoutParams = FrameLayout.LayoutParams(ringSize, ringSize)
        background = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.OVAL
            setStroke(ringSize / 30, android.graphics.Color.WHITE)
        }
        alpha = 0f
    }

    val rootLayout = FrameLayout(androidContext).apply {
        layoutParams = ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.MATCH_PARENT
        )
        addView(previewView)
        addView(ghostOverlay)
        addView(gridView)
        addView(aidsView)
        addView(focusRing)
    }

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
    // Claude: the camera page is locked to portrait, so photos follow how the phone is held rather than the screen.
    // Spheres stay in the phone's own frame because their guide overlay is drawn on the portrait screen.
    fun captureRotation(): Int =
        if (isSphere3d.value || sphereTargets.value.isNotEmpty()) Surface.ROTATION_0 else deviceRotation().value / 90
    try {
        // Game rotation vector uses gyro+accel only — no magnetometer drift in heading
        rotationSensor = sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
            ?: sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
        if (rotationSensor != null) {
            val listener = object : SensorEventListener {
                val R = FloatArray(9)
                val remappedR = FloatArray(9)
                override fun onSensorChanged(event: SensorEvent) {
                    SensorManager.getRotationMatrixFromVector(R, event.values)
                    // Claude: no remap; the page is locked to portrait, so screen axes are the phone's own
                    System.arraycopy(R, 0, remappedR, 0, 9)
                    if (showGrid.value) gridView.setUp(R[6], R[7], R[8])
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
                    ghostOverlay.update(lastGhostFrames, sphereTargets.value, aimProgress, currentAzimuth, currentElevation, currentRoll, Surface.ROTATION_0, sphereFov.value.first, sphereFov.value.second)
                }
                override fun onAccuracyChanged(sensor: Sensor, accuracy: Int) {}
            }
            rotationListener = listener
        }
    } catch (e: Exception) {
        Log.e("CameraView", "Rotation sensor init failed", e)
    }
    kiteContext.activityOrNull?.lifecycle?.addObserver(lifecycleObserver)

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

            // Claude: lenses are named by zoom against the main back camera, using 35 mm-equivalent focal lengths
            // so sensors of different sizes compare fairly
            fun equivalentFocal(chars: CameraCharacteristics): Float? {
                val focal = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: return null
                val size = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE) ?: return null
                return focal * 43.27f / kotlin.math.hypot(size.width, size.height)
            }
            val mainFocal = logicalIds.firstNotNullOfOrNull { id ->
                val chars = cameraManager.getCameraCharacteristics(id)
                if (chars.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK) equivalentFocal(chars) else null
            }
            fun zoomLabel(chars: CameraCharacteristics): String {
                val ratio = equivalentFocal(chars)?.let { f -> mainFocal?.let { f / it } } ?: return "Back"
                val whole = kotlin.math.round(ratio)
                return if (ratio >= 1f && kotlin.math.abs(ratio - whole) < 0.15f) "${whole.toInt()}×" else "%.1f×".format(ratio)
            }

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
                        CameraCharacteristics.LENS_FACING_BACK -> zoomLabel(chars)
                        CameraCharacteristics.LENS_FACING_FRONT -> "Front"
                        else -> "Cam"
                    }
                    if (cameras.any { it.label == label }) continue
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

            // Claude: a physical lens matching one already listed (usually the main one) would just duplicate it;
            // front physical lenses are left out because the logical front camera covers them
            for (phys in backPhys) {
                val label = zoomLabel(cameraManager.getCameraCharacteristics(phys.id))
                if (cameras.any { it.label == label }) continue
                val sel = logicalSelectorFor(phys.id) ?: continue
                cameras.add(CameraEntry(nextIndex, label,
                    isPhysical = true, logicalSelector = sel, physicalCameraId = phys.id))
                nextIndex++
            }
        } catch (e: Exception) {
            Log.e("CameraView", "Lens discovery via CameraManager failed", e)
        }
        if (cameras.isEmpty()) {
            cameras.add(CameraEntry(0, "1×", logicalSelector = CameraSelector.DEFAULT_BACK_CAMERA))
            cameras.add(CameraEntry(1, "Front", logicalSelector = CameraSelector.DEFAULT_FRONT_CAMERA))
        }
        onCameraLabels?.invoke(cameras.map { it.label })
        Log.d("CameraView", "Discovered ${cameras.size} cameras: ${cameras.map { it.label }}")
    }
    discoverLenses()

    var imageCapture: ImageCapture? = null
    var meterAnalysis: ImageAnalysis? = null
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

    // Claude: Camera2CameraControl keeps only the last option set it was given, so every change rebuilds the whole
    // set from these in cameraOptions()
    var exposureLockRequested = false
    var sphereLocked = false
    var focusStackDistance: Float? = null
    var starTrailOptions: Map<CaptureRequest.Key<*>, Any>? = null
    // Claude: written on the camera thread from capture results, read when Pro needs the automatic half of shutter/ISO
    var autoExposureNs = 10_000_000L
    var autoIso = 100
    var exposureRange = android.util.Range(100_000L, 1_000_000_000L)
    var isoRange = android.util.Range(100, 3200)

    /** Returns the Camera2 options for the current exposure locks, Pro settings and focus-stack step. */
    fun cameraOptions(): Map<CaptureRequest.Key<*>, Any> = buildMap {
        if (exposureLockRequested || sphereLocked) {
            put(CaptureRequest.CONTROL_AE_LOCK, true)
            put(CaptureRequest.CONTROL_AWB_LOCK, true)
        }
        val p = pro?.takeIf { it.on.value && photo?.active?.value == true }
        if (p != null) {
            val shutter = p.shutterNs()
            val iso = p.isoValue()
            if (shutter != null || iso != null) {
                // Claude: Camera2 has no shutter or ISO priority, so the automatic one keeps the light last metered
                val light = autoExposureNs.toDouble() * autoIso
                put(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                put(CaptureRequest.SENSOR_EXPOSURE_TIME, shutter ?: (light / iso!!).toLong().coerceIn(exposureRange.lower, exposureRange.upper))
                put(CaptureRequest.SENSOR_SENSITIVITY, iso ?: (light / shutter!!).toInt().coerceIn(isoRange.lower, isoRange.upper))
            }
            when (p.whiteBalancePreset()) {
                1 -> CaptureRequest.CONTROL_AWB_MODE_DAYLIGHT
                2 -> CaptureRequest.CONTROL_AWB_MODE_CLOUDY_DAYLIGHT
                3 -> CaptureRequest.CONTROL_AWB_MODE_INCANDESCENT
                4 -> CaptureRequest.CONTROL_AWB_MODE_FLUORESCENT
                else -> null
            }?.let { put(CaptureRequest.CONTROL_AWB_MODE, it) }
            p.focusDiopters()?.let {
                put(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                put(CaptureRequest.LENS_FOCUS_DISTANCE, it)
            }
        }
        focusStackDistance?.let {
            put(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
            put(CaptureRequest.LENS_FOCUS_DISTANCE, it)
        }
        starTrailOptions?.let { putAll(it) }
    }

    /** Hands [cameraOptions] to the camera; returns the camera's future, or `null` when no camera is bound. */
    fun applyCameraOptions() = currentCamera?.cameraControl?.let { control ->
        val builder = CaptureRequestOptions.Builder()
        @Suppress("UNCHECKED_CAST")
        cameraOptions().forEach { (key, value) -> builder.setCaptureRequestOption(key as CaptureRequest.Key<Any>, value) }
        Camera2CameraControl.from(control).setCaptureRequestOptions(builder.build())
    }

    fun setExposureLock(lock: Boolean) {
        exposureLockRequested = lock
        applyCameraOptions()
    }

    /** Returns the exposure-compensation index for [ev] on top of the user's [exposureBias]. */
    fun biasIndex(ev: Float = 0f): Int {
        val state = currentCamera?.cameraInfo?.exposureState ?: return 0
        return evIndex(ev + exposureBias.value, state.exposureCompensationStep.toFloat(), state.exposureCompensationRange)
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

    // Claude: analysis frames don't carry their exposure time, so it's looked up from the camera's capture results
    val analysisExposures = java.util.concurrent.ConcurrentHashMap<Long, Long>()

    /** Writes the gyroscope readings during the analysis frame [image] next to its saved copy [file]. */
    fun traceAnalysisFrame(image: ImageProxy, file: File) {
        val exposureNs = analysisExposures[image.imageInfo.timestamp] ?: return
        val screenDegrees = when (captureRotation()) {
            Surface.ROTATION_90 -> 90; Surface.ROTATION_180 -> 180; Surface.ROTATION_270 -> 270; else -> 0
        }
        val realtime = currentCamera?.let {
            Camera2CameraInfo.from(it.cameraInfo).getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE)
        } == CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
        gyro.writeTrace(gyroTraceFor(file.path), image.imageInfo.timestamp, exposureNs / 1e9, screenDegrees, currentHfovDeg, realtime)
    }

    fun sphere3dAnalyze(image: ImageProxy) {
        image.use {
            val (az, pitch, roll) = latestOrientation.get()
            val rec = sphere3dRecorder.get()
            if (rec == null) {
                if (!grabFillFrame.getAndSet(false)) return
                val dir = lastSphere3dDir.get() ?: run { mainExecutor.execute { singleShotBusy = false }; return }
                val file = File(dir, "fill_${System.currentTimeMillis()}.jpg")
                saveUpright(image, file)
                traceAnalysisFrame(image, file)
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
                traceAnalysisFrame(image, File(rec.dir, name))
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
                    cameraMessage.value = "Turn a full circle to make a 3D sphere"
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
        val old = root.listFiles()
        appScope.launch { old?.forEach { it.deleteRecursively() } }
        val dir = File(root, System.currentTimeMillis().toString()).also { it.mkdirs() }
        setExposureLock(true)
        sphere3dRecorder.set(Sphere3dRecorder(dir))
        Log.d("CameraView", "3D sphere recording started: $dir")
    }

    // ── Motion magnification recording (analysis thread) ────────────────
    class MagnifyRecorder(val dir: File) {
        var startNs = -1L
        val lines = StringBuilder()
        var count = 0
        var done = false
    }
    val magnifyRecorder = java.util.concurrent.atomic.AtomicReference<MagnifyRecorder?>(null)
    var onMagnifyRecorded: (File?) -> Unit = {}

    /** Saves [image] into the running magnification recording and returns `true`, or returns `false` when none runs. */
    fun magnifyAnalyze(image: ImageProxy): Boolean {
        val rec = magnifyRecorder.get() ?: return false
        image.use {
            if (rec.done) return true
            if (rec.startNs < 0) rec.startNs = image.imageInfo.timestamp
            val name = "%04d.jpg".format(rec.count++)
            saveUpright(image, File(rec.dir, name))
            rec.lines.append("$name ${image.imageInfo.timestamp}\n")
            if (image.imageInfo.timestamp - rec.startNs < 5_000_000_000L) return true
            rec.done = true
            File(rec.dir, "frames.txt").writeText(rec.lines.toString())
            magnifyRecorder.set(null)
            Log.d("CameraView", "Magnify recorded ${rec.count} frames")
            mainExecutor.execute { onMagnifyRecorded(rec.dir) }
        }
        return true
    }

    // ── Photo Sphere parallax meter (analysis thread) ───────────────────
    val parallaxMeter by lazy { ParallaxMeter() }
    val parallaxActive = java.util.concurrent.atomic.AtomicBoolean(false)
    val grabParallaxReference = java.util.concurrent.atomic.AtomicBoolean(false)
    var lastParallaxNs = 0L
    // Claude: written on the analysis thread, read by auto-capture on the sensor thread
    val lastParallax = java.util.concurrent.atomic.AtomicReference<ParallaxReading?>(null)

    // ── Photo mode's document finder (analysis thread) ──────────────────
    var lastPageCheckNs = 0L
    /** Looks for a page in [image] about twice a second while Photo mode wants it; leaves [image] open. */
    fun pageCheck(image: ImageProxy) {
        val p = photo ?: return
        val wanted = p.active.value && p.findPages.value
        if (!wanted || image.imageInfo.timestamp - lastPageCheckNs < 500_000_000L) {
            if (!wanted && p.pageFound.value) mainExecutor.execute { p.pageFound.value = false }
            return
        }
        lastPageCheckNs = image.imageInfo.timestamp
        // Claude: the Y plane is the grey image; rows may be padded, so copy them one at a time
        val plane = image.planes[0]
        val buffer = plane.buffer.duplicate()
        val gray = org.opencv.core.Mat(image.height, image.width, org.opencv.core.CvType.CV_8UC1)
        val row = ByteArray(image.width)
        for (y in 0 until image.height) {
            buffer.position(y * plane.rowStride)
            buffer.get(row)
            gray.put(y, 0, row)
        }
        val found = findPage(gray) != null
        gray.release()
        if (found != p.pageFound.value) mainExecutor.execute { p.pageFound.value = found }
    }

    // ── Histogram and zebras (analysis thread) ──────────────────────────
    var lastAidsNs = 0L
    /** Measures [image]'s brightness for the histogram and the over-exposure stripes; leaves [image] open. */
    fun exposureAids(image: ImageProxy) {
        val histogramOn = showHistogram.value || exposureSliderShown.value
        val zebrasOn = showZebras.value
        if (!histogramOn && !zebrasOn) {
            if (aidsView.showing) mainExecutor.execute { aidsView.update(null, null, 0, 0, 0) }
            return
        }
        if (image.imageInfo.timestamp - lastAidsNs < 150_000_000L) return
        lastAidsNs = image.imageInfo.timestamp
        val plane = image.planes[0]
        val buffer = plane.buffer.duplicate()
        // Claude: every 8th pixel is plenty for both and keeps this cheap
        val gw = image.width / 8; val gh = image.height / 8
        val histogram = IntArray(64)
        val clipped = BooleanArray(gw * gh)
        for (gy in 0 until gh) for (gx in 0 until gw) {
            val v = buffer.get(gy * 8 * plane.rowStride + gx * 8).toInt() and 0xFF
            histogram[v shr 2]++
            clipped[gy * gw + gx] = v >= 245
        }
        // Claude: the buffer is rotated to suit how the phone is held, but the preview always faces the portrait screen
        val screenRotation = (image.imageInfo.rotationDegrees + captureRotation() * 90) % 360
        mainExecutor.execute {
            aidsView.update(if (histogramOn) histogram else null, if (zebrasOn) clipped else null, gw, gh, screenRotation)
        }
    }

    // ── Focus peaking for Pro manual focus (analysis thread) ────────────
    var lastPeakingNs = 0L
    /** Marks the in-focus edges of [image] while Pro's manual focus is on; leaves [image] open. */
    fun focusPeaking(image: ImageProxy) {
        val on = pro != null && pro.on.value && photo?.active?.value == true && pro.focusDiopters() != null
        if (!on) {
            if (aidsView.peakingShown) mainExecutor.execute { aidsView.updatePeaking(null, 0, 0, 0) }
            return
        }
        if (image.imageInfo.timestamp - lastPeakingNs < 100_000_000L) return
        lastPeakingNs = image.imageInfo.timestamp
        val plane = image.planes[0]
        val buffer = plane.buffer.duplicate()
        val stride = plane.rowStride
        fun luma(x: Int, y: Int) = buffer.get(y * stride + x).toInt() and 0xFF
        val step = 4
        val gw = image.width / step; val gh = image.height / step
        val sharp = BooleanArray(gw * gh)
        for (gy in 1 until gh - 1) for (gx in 1 until gw - 1) {
            val x = gx * step; val y = gy * step
            // Claude: a one-pixel Laplacian only responds to fine detail, which only the focused plane has
            val laplacian = 4 * luma(x, y) - luma(x - 1, y) - luma(x + 1, y) - luma(x, y - 1) - luma(x, y + 1)
            sharp[gy * gw + gx] = abs(laplacian) > 40
        }
        val screenRotation = (image.imageInfo.rotationDegrees + captureRotation() * 90) % 360
        mainExecutor.execute { aidsView.updatePeaking(sharp, gw, gh, screenRotation) }
    }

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

    var minFocusDiopters = 0f

    fun startCamera(entry: CameraEntry) {
        if (viewDetached) return
        currentEntry = entry
        // Claude: the Camera2 capture rebinds currentEntry when it's done
        if (camera2Busy) return
        if (!cameraPermissionGranted) {
            Log.d("CameraView", "Camera permission not granted; not binding")
            return
        }
        val provider = cameraProvider ?: return
        val lifecycleOwner = kiteContext.activityOrNull ?: return
        Log.d("CameraView", "startCamera: ${entry.label}")
        unbindOwn()

        val previewBuilder = Preview.Builder()
        val imageCaptureBuilder = ImageCapture.Builder()

        imageCaptureBuilder.setTargetRotation(captureRotation())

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
        currentCamera = try {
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
                    .setTargetRotation(captureRotation())
                if (entry.isPhysical && entry.physicalCameraId != null) {
                    Camera2Interop.Extender(analysisBuilder).setPhysicalCameraId(entry.physicalCameraId)
                }
                Camera2Interop.Extender(analysisBuilder).setSessionCaptureCallback(object : android.hardware.camera2.CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureCompleted(
                        session: android.hardware.camera2.CameraCaptureSession,
                        request: CaptureRequest,
                        result: android.hardware.camera2.TotalCaptureResult,
                    ) {
                        val timestamp = result.get(android.hardware.camera2.CaptureResult.SENSOR_TIMESTAMP) ?: return
                        analysisExposures[timestamp] = result.get(android.hardware.camera2.CaptureResult.SENSOR_EXPOSURE_TIME) ?: return
                        if (analysisExposures.size > 120) analysisExposures.keys.filter { it < timestamp - 2_000_000_000L }.forEach(analysisExposures::remove)
                    }
                })
                val analysis = analysisBuilder.build().also { it.setAnalyzer(analysisExecutor) { image -> sphere3dAnalyze(image) } }
                imageCapture = null; meterAnalysis = null
                boundUseCases = arrayOf(previewUseCase, analysis)
                provider.bindToLifecycle(lifecycleOwner, entry.logicalSelector, previewUseCase, analysis)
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
                meterBuilder.setTargetRotation(captureRotation())
                Camera2Interop.Extender(meterBuilder).setSessionCaptureCallback(object : android.hardware.camera2.CameraCaptureSession.CaptureCallback() {
                    var lastLiveMs = 0L
                    override fun onCaptureCompleted(
                        session: android.hardware.camera2.CameraCaptureSession,
                        request: CaptureRequest,
                        result: android.hardware.camera2.TotalCaptureResult,
                    ) {
                        val exposure = result.get(android.hardware.camera2.CaptureResult.SENSOR_EXPOSURE_TIME) ?: return
                        val iso = result.get(android.hardware.camera2.CaptureResult.SENSOR_SENSITIVITY) ?: return
                        if (result.get(android.hardware.camera2.CaptureResult.CONTROL_AE_MODE) != CaptureRequest.CONTROL_AE_MODE_OFF) {
                            autoExposureNs = exposure; autoIso = iso
                        }
                        val p = pro ?: return
                        val now = android.os.SystemClock.elapsedRealtime()
                        if (!p.on.value || now - lastLiveMs < 500) return
                        lastLiveMs = now
                        val focus = result.get(android.hardware.camera2.CaptureResult.LENS_FOCUS_DISTANCE)?.takeIf { p.minFocusDiopters.value > 0f }
                        val live = "${shutterText(exposure)} · ISO $iso" + (focus?.let { " · ${focusText(it)}" } ?: "")
                        mainExecutor.execute { p.live.value = live }
                    }
                })
                val meterUseCase = meterBuilder.build().also {
                    meterAnalysis = it
                    it.setAnalyzer(analysisExecutor) { image -> if (!magnifyAnalyze(image)) { pageCheck(image); exposureAids(image); focusPeaking(image); parallaxAnalyze(image) } }
                }
                try {
                    boundUseCases = arrayOf(previewUseCase, imageCaptureUseCase, meterUseCase)
                    provider.bindToLifecycle(lifecycleOwner, entry.logicalSelector, previewUseCase, imageCaptureUseCase, meterUseCase)
                } catch (e: IllegalArgumentException) {
                    Log.w("CameraView", "No room for the parallax meter stream on ${entry.label}: ${e.message}")
                    meterAnalysis = null
                    boundUseCases = arrayOf(previewUseCase, imageCaptureUseCase)
                    provider.bindToLifecycle(lifecycleOwner, entry.logicalSelector, previewUseCase, imageCaptureUseCase)
                }
            }
        } catch (e: Exception) {
            Log.e("CameraView", "Couldn't bind ${entry.label}", e)
            cameraMessage.value = "The camera couldn't start"
            imageCapture = null; meterAnalysis = null
            null
        }
        val camera = currentCamera ?: return
        Log.d("CameraView", "Camera bound: ${entry.label}")
        camera.cameraControl.setExposureCompensationIndex(biasIndex())
        // Claude: a rebind resets the zoom, and the zoom reactive only runs when the zoom changes
        camera.cameraControl.setZoomRatio(if (photo?.active?.value == true) photo.zoom.value else 1f)
        applyCameraOptions()

        // Read actual FOV from camera characteristics
        try {
            val cameraManager = androidContext.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            val camId = if (entry.isPhysical) entry.physicalCameraId
                else Camera2CameraInfo.from(camera.cameraInfo).cameraId
            val chars = cameraManager.getCameraCharacteristics(camId!!)
            chars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)?.let { exposureRange = it }
            chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)?.let { isoRange = it }
            minFocusDiopters = chars.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
            pro?.let { p ->
                p.shutterStops.value = listOf(8000, 4000, 2000, 1000, 500, 250, 125, 60, 30, 15, 8, 4, 2, 1)
                    .map { 1_000_000_000L / it }.filter { it in exposureRange.lower..exposureRange.upper }
                p.isoStops.value = listOf(50, 100, 200, 400, 800, 1600, 3200, 6400, 12800).filter { it in isoRange.lower..isoRange.upper }
                p.minFocusDiopters.value = minFocusDiopters
            }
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
        if (camera2Busy) cameraMessage.value = "The lens changes once this capture is done"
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
    fun requestCamera() {
        Log.d("CameraView", "Requesting camera permissions")
        // Claude: saving to the gallery needs storage access before Android 10; ask with the camera so the first shot can save
        val permissions = if (android.os.Build.VERSION.SDK_INT < android.os.Build.VERSION_CODES.Q)
            arrayOf(Manifest.permission.CAMERA, Manifest.permission.WRITE_EXTERNAL_STORAGE)
        else arrayOf(Manifest.permission.CAMERA)
        val activity = kiteContext.activityOrNull ?: return
        activity.requestPermissions(*permissions) {
            // Claude: the result only lists permissions that were asked for, so check the camera directly
            val granted = androidx.core.content.ContextCompat.checkSelfPermission(activity, Manifest.permission.CAMERA) ==
                android.content.pm.PackageManager.PERMISSION_GRANTED
            Log.d("CameraView", "Camera permission granted: $granted")
            cameraDenied.value = !granted
            if (granted) {
                cameraPermissionGranted = true
                startCamera(currentEntry ?: cameras.firstOrNull() ?: return@requestPermissions)
            }
        }
    }
    cameraDenied.value = false
    if (!cameraPermissionGranted) requestCamera()
    var retryInitial = true
    reactive {
        cameraPermissionRetries()
        if (retryInitial) { retryInitial = false; return@reactive }
        requestCamera()
    }

    // ── Tap to focus, long-press to lock focus and exposure ─────────────
    var userLocked = false
    fun focusAt(x: Float, y: Float, lock: Boolean) {
        val control = currentCamera?.cameraControl ?: return
        val point = previewView.meteringPointFactory.createPoint(x, y)
        val action = androidx.camera.core.FocusMeteringAction.Builder(point).apply {
            if (lock) disableAutoCancel() else setAutoCancelDuration(5, java.util.concurrent.TimeUnit.SECONDS)
        }.build()
        if (userLocked && !lock) { setExposureLock(false); userLocked = false }
        control.startFocusAndMetering(action)
        if (lock) {
            setExposureLock(true); userLocked = true
            cameraMessage.value = "Focus and exposure locked. Tap to unlock"
        }
        focusRing.animate().cancel()
        focusRing.x = x - ringSize / 2f; focusRing.y = y - ringSize / 2f
        focusRing.alpha = 1f; focusRing.scaleX = 1.3f; focusRing.scaleY = 1.3f
        focusRing.animate().scaleX(1f).scaleY(1f).setDuration(200).withEndAction {
            if (!lock) focusRing.animate().alpha(0f).setStartDelay(1200).setDuration(300)
        }
        exposureSliderShown.value = true
    }
    val gestures = android.view.GestureDetector(androidContext, object : android.view.GestureDetector.SimpleOnGestureListener() {
        override fun onDown(e: android.view.MotionEvent) = true
        override fun onSingleTapUp(e: android.view.MotionEvent): Boolean { focusAt(e.x, e.y, lock = false); return true }
        override fun onLongPress(e: android.view.MotionEvent) { focusAt(e.x, e.y, lock = true) }
    })
    @Suppress("ClickableViewAccessibility")
    previewView.setOnTouchListener { _, event -> gestures.onTouchEvent(event) }

    reactive { gridView.on = showGrid() }

    reactive {
        exposureBias()
        // Claude: a running bracket sets its own exposures and restores the bias when it finishes
        if (!captureChainActive) currentCamera?.cameraControl?.setExposureCompensationIndex(biasIndex())
    }

    /**
     * Takes a photo into [file] keeping the camera's EXIF data, and writes the gyroscope readings during it next
     * to it (see [gyroTraceFor]); [onStarted] runs as the exposure starts and [then] gets whether it worked.
     */
    fun captureWithGyro(file: File, onStarted: () -> Unit = {}, then: (Boolean) -> Unit) {
        val ic = imageCapture ?: return then(false)
        val screenDegrees = when (captureRotation()) {
            Surface.ROTATION_90 -> 90; Surface.ROTATION_180 -> 180; Surface.ROTATION_270 -> 270; else -> 0
        }
        val realtime = currentCamera?.let {
            Camera2CameraInfo.from(it.cameraInfo).getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE)
        } == CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
        val hfov = currentHfovDeg
        ic.takePicture(mainExecutor, object : ImageCapture.OnImageCapturedCallback() {
            override fun onCaptureStarted() = onStarted()
            override fun onCaptureSuccess(image: ImageProxy) {
                // Claude: the in-memory capture gives the exposure's start time, which the file capture hides
                val start = image.imageInfo.timestamp
                val rotation = image.imageInfo.rotationDegrees
                val bytes = image.use { val b = it.planes[0].buffer; ByteArray(b.remaining()).also(b::get) }
                // Claude: not cancelled on leaving, so a Photo-mode shot taken just before still reaches processPhoto
                appScope.launch {
                    val ok = try {
                        file.writeBytes(bytes)
                        val exif = ExifInterface(file.path)
                        exif.setAttribute(ExifInterface.TAG_ORIENTATION, when (rotation) {
                            90 -> ExifInterface.ORIENTATION_ROTATE_90; 180 -> ExifInterface.ORIENTATION_ROTATE_180
                            270 -> ExifInterface.ORIENTATION_ROTATE_270; else -> ExifInterface.ORIENTATION_NORMAL
                        }.toString())
                        exif.saveAttributes()
                        val exposure = exif.getAttributeDouble(ExifInterface.TAG_EXPOSURE_TIME, 0.0)
                        delay(150) // Claude: let the gyro readings from the end of the exposure arrive
                        if (gyro.running) gyro.writeTrace(gyroTraceFor(file.path), start, exposure, screenDegrees, hfov, realtime)
                        true
                    } catch (e: Exception) {
                        Log.e("CameraView", "Couldn't save ${file.name}", e); false
                    }
                    withContext(NonCancellable + Dispatchers.Main) { then(ok) }
                }
            }
            override fun onError(exc: ImageCaptureException) {
                Log.e("CameraView", "Capture failed", exc)
                then(false)
            }
        })
    }

    // Claude: sphere frames are sharpened one at a time in the background, replacing the file once done
    val sphereDeblurQueue = kotlinx.coroutines.sync.Mutex()
    fun deblurInPlace(file: File) = processingScope.launch {
        sphereDeblurQueue.withLock {
            val photo = loadUpright(file.path, 0, 0) ?: return@withLock
            val sharp = deblurByGyro(photo, gyroTraceFor(file.path))
            photo.release()
            if (sharp == null) return@withLock
            val tmp = File(file.parentFile, "${file.name}.tmp")
            val bgr = org.opencv.core.Mat(); org.opencv.imgproc.Imgproc.cvtColor(sharp, bgr, org.opencv.imgproc.Imgproc.COLOR_RGB2BGR)
            org.opencv.imgcodecs.Imgcodecs.imwrite(tmp.path + ".jpg", bgr, org.opencv.core.MatOfInt(org.opencv.imgcodecs.Imgcodecs.IMWRITE_JPEG_QUALITY, 92))
            bgr.release(); sharp.release()
            // Claude: the stitcher may read the frame at any time, so the sharp copy replaces it in one rename
            File(tmp.path + ".jpg").renameTo(file)
            Log.d("CameraView", "Sharpened sphere frame ${file.name}")
        }
    }

    fun captureSingleShot() {
        Log.d("CameraView", "captureSingleShot")
        // Claude: orientation is reported only once the frame is saved, so frames and orientations never drift apart
        var azimuth = currentAzimuth; var elevation = currentElevation; var roll = currentRoll
        if (imageCapture == null || singleShotBusy) return
        singleShotBusy = true
        val captureDir = File(androidContext.filesDir, "captures/${System.currentTimeMillis()}").also { it.mkdirs() }
        val file = File(captureDir, "shot.jpg")
        captureWithGyro(file, onStarted = {
            // Claude: the exposure starts after metering, ~150 ms after the trigger; the phone may have moved since
            azimuth = currentAzimuth; elevation = currentElevation; roll = currentRoll
            grabParallaxReference.set(true)
        }) { ok ->
            singleShotBusy = false
            if (viewDetached) return@captureWithGyro
            if (ok) {
                Log.d("CameraView", "Single shot saved: ${file.absolutePath}")
                deblurInPlace(file)
                onSphereFrameOrientation?.invoke(azimuth, elevation, roll)
                onImagesCaptured(listOf(file.absolutePath))
            } else onImagesCaptured(emptyList())
        }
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
            if (currentIdx >= offsets.size || imageCapture == null || viewDetached) {
                Log.d("CameraView", "Bracket sequence complete: $capturedFiles")
                captureProgress.value = null
                control?.setExposureCompensationIndex(biasIndex())
                captureChainActive = false
                if (!viewDetached) onImagesCaptured(capturedFiles)
                return
            }
            captureProgress.value = currentIdx / offsets.size.toFloat()
            val index = biasIndex(offsets[currentIdx])
            val captureAction: () -> Unit = {
                val file = File(bracketDir, "shot_${currentIdx}.jpg")
                captureWithGyro(file) { ok ->
                    if (ok) capturedFiles.add(file.absolutePath)
                    currentIdx++; takeNext()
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
            if (currentIdx >= frameCount || imageCapture == null || viewDetached) {
                captureProgress.value = null
                control?.setExposureCompensationIndex(biasIndex())
                Log.d("CameraView", "Night sight complete: $capturedFiles")
                captureChainActive = false
                if (!viewDetached) callback(capturedFiles)
                return
            }
            captureProgress.value = currentIdx / frameCount.toFloat()
            val index = biasIndex(2.0f)
            val captureAction: () -> Unit = {
                val file = File(nsDir, "frame_${currentIdx}.jpg")
                captureWithGyro(file) { ok ->
                    if (ok) capturedFiles.add(file.absolutePath)
                    currentIdx++; takeNext()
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
        if (minFocusDiopters <= 0f) {
            cameraMessage.value = "This lens has fixed focus, so it can't focus stack"
            return
        }
        captureChainActive = true
        Log.d("CameraView", "Focus stack capture: $frameCount frames")
        val capturedFiles = mutableListOf<String>()
        val control = currentCamera?.cameraControl
        val fsDir = File(androidContext.filesDir, "focusstack/${System.currentTimeMillis()}").also { it.mkdirs() }
        var currentIdx = 0

        fun takeNext() {
            val ic = imageCapture
            if (currentIdx >= frameCount || ic == null || viewDetached) {
                captureProgress.value = null
                control?.setExposureCompensationIndex(biasIndex())
                focusStackDistance = null
                applyCameraOptions()
                Log.d("CameraView", "Focus stack complete: $capturedFiles")
                captureChainActive = false
                if (!viewDetached) callback(capturedFiles)
                return
            }
            captureProgress.value = currentIdx / frameCount.toFloat()
            // Claude: from infinity (0 diopters) to the closest distance this lens can focus at
            val focusDistance = minFocusDiopters * currentIdx / (frameCount - 1).coerceAtLeast(1)
            val captureAction: () -> Unit = {
                val file = File(fsDir, "frame_${currentIdx}.jpg")
                ic.takePicture(
                    ImageCapture.OutputFileOptions.Builder(file).build(), mainExecutor,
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
            }
            focusStackDistance = focusDistance
            val applied = try { applyCameraOptions() } catch (e: Exception) {
                Log.e("CameraView", "Focus distance control not supported, capturing without focus change", e)
                null
            }
            if (applied != null) applied.addListener(captureAction, mainExecutor) else captureAction()
        }
        takeNext()
    }

    // ── Camera2-only captures (spatial, Quad Bayer, astro, RAW) ─────────
    // Claude: Camera2 needs the camera to itself, so CameraX lets go until the capture is done
    fun beginCamera2() {
        camera2Busy = true
        unbindOwn()
    }
    fun endCamera2() {
        camera2Busy = false
        currentEntry?.let { startCamera(it) }
    }

    /**
     * Returns the Camera2 id for [entry]: its physical lens when Camera2 can open that on its own, else the camera
     * CameraX is showing, or `null` when there's neither.
     */
    fun camera2IdFor(entry: CameraEntry, manager: CameraManager): String? {
        // Claude: most phones hide their physical lenses from cameraIdList, and openCamera() refuses hidden ids;
        // reaching those would need a logical-camera session with OutputConfiguration.setPhysicalCameraId
        val physical = entry.physicalCameraId?.takeIf { it in manager.cameraIdList }
        if (entry.physicalCameraId != null && physical == null) cameraMessage.value = "This lens can't shoot RAW, so the main camera does"
        return physical ?: currentCamera?.let { QuadBayerEngine.getCameraId(it) }
    }

    // ── Spatial / 3D Stereo Pair Capture ───────────────────────────────
    // Claude: the one-lens fallback's first photo, kept until the second press
    var spatialLeftShot: String? = null
    var spatialBaseHint: String? = null
    // Claude: main + ultrawide lens when the phone offers both, else two shots from one lens moved by hand
    fun captureSpatialPair(callback: (List<String>) -> Unit) {
        if (captureChainActive) {
            Log.w("CameraView", "Capture already in progress, ignoring spatial trigger")
            return
        }
        val manager = androidContext.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val lenses = try { findStereoLenses(manager, captureRotation()) } catch (e: Exception) {
            Log.e("CameraView", "Stereo lens lookup failed", e); null
        }
        val entry = currentEntry
        if (lenses != null && entry != null && android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.P) {
            captureChainActive = true
            val screenDegrees = when (captureRotation()) {
                Surface.ROTATION_90 -> 90; Surface.ROTATION_180 -> 180; Surface.ROTATION_270 -> 270; else -> 0
            }
            val dir = File(androidContext.filesDir, "spatial/${System.currentTimeMillis()}").also { it.mkdirs() }
            Log.d("CameraView", "Spatial pair capture: left=${lenses.leftId} right=${lenses.rightId}")
            // Claude: the two-lens session is Camera2-only
            beginCamera2()
            processingScope.launch {
                val paths = try { captureStereoPair(manager, lenses, screenDegrees, dir) } catch (e: Throwable) {
                    Log.e("CameraView", "3D capture failed", e); null
                }
                withContext(Dispatchers.Main) {
                    endCamera2()
                    captureChainActive = false
                    if (paths == null) cameraMessage.value = "3D capture failed"
                    callback(paths ?: emptyList())
                }
            }
            return
        }
        // Claude: phones without a second back lens fall back to two presses, with the user sliding the phone between them
        val ic = imageCapture ?: return
        val leftShot = spatialLeftShot
        val dir = leftShot?.let { File(it).parentFile } ?: File(androidContext.filesDir, "spatial/${System.currentTimeMillis()}").also { it.mkdirs() }
        val file = File(dir, if (leftShot == null) "left.jpg" else "right.jpg")
        Log.d("CameraView", "Spatial same-lens shot: ${file.name}")
        captureChainActive = true
        ic.takePicture(ImageCapture.OutputFileOptions.Builder(file).build(), mainExecutor, object : ImageCapture.OnImageSavedCallback {
            override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                captureChainActive = false
                if (leftShot == null) {
                    spatialLeftShot = file.absolutePath
                    spatialHint.value = SLIDE_FOR_SECOND_SHOT
                } else {
                    spatialLeftShot = null
                    spatialHint.value = spatialBaseHint
                    callback(listOf(leftShot, file.absolutePath))
                }
            }
            override fun onError(exc: ImageCaptureException) {
                captureChainActive = false
                Log.e("CameraView", "Spatial shot failed", exc)
                cameraMessage.value = "Photo failed, press again"
            }
        })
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
        val cameraId = camera2IdFor(entry, camManager) ?: run {
            Log.e("CameraView", "Quad Bayer: no active camera")
            done(emptyList()); return
        }

        val info = QuadBayerEngine.detectRawCapability(camManager, cameraId)
        if (!info.supportsRaw) {
            Log.e("CameraView", "RAW not supported on camera $cameraId")
            cameraMessage.value = "RAW not supported on this camera"
            done(emptyList()); return
        }

        Log.d("CameraView", "Quad Bayer capture: $framesPerBracket frames/bracket, sensor ${info.pixelArraySize}")
        beginCamera2()

        processingScope.launch {
            try {
                if (pipeHdr && framesPerBracket >= 1) {
                    // ── HDR pipe: 3 brackets × N frames each ──
                    val bracketEVs = listOf(-2f, 0f, 2f)
                    val algo = quadBayerAlgorithm.value

                    val bounds = QuadBayerEngine.getSensorInfo(androidContext, cameraId)

                    withContext(Dispatchers.Main) {
                        cameraMessage.value = "Quad Bayer: metering scene..."
                    }
                    val meter = QuadBayerEngine.measureAutoExposure(androidContext, cameraId, info, bounds)

                    if (meter == null) {
                        withContext(Dispatchers.Main) {
                            endCamera2()
                            cameraMessage.value = "Quad Bayer: metering failed"
                            done(emptyList())
                        }
                        return@launch
                    }

                    val bracketJpegs = mutableListOf<String>()
                    val totalBrackets = bracketEVs.size

                    withContext(Dispatchers.Main) {
                        cameraMessage.value = "Quad Bayer HDR: capturing $totalBrackets brackets..."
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
                            val result = processQuadBayer(rawPaths, QuadBayerOptions(
                                algorithm = algo, saveDng = quadBayerSaveDng.value, smartSelection = quadBayerSmartSelection.value,
                                bracket = BracketInfo(targetExp, targetIso, meter.whiteBalance),
                            ))
                            if (result != null) {
                                bracketJpegs.add(result)
                                withContext(Dispatchers.Main) {
                                    cameraMessage.value = "Quad Bayer HDR: bracket ${bi+1}/$totalBrackets done"
                                }
                            }
                        }
                    }

                    Log.d("CameraView", "Quad Bayer HDR: bracketJpegs final size=${bracketJpegs.size} paths=${bracketJpegs}")
                    withContext(Dispatchers.Main) {
                        endCamera2()
                        if (bracketJpegs.size >= 2) {
                            cameraMessage.value = "Quad Bayer HDR: ${bracketJpegs.size} brackets ready"
                            done(bracketJpegs)
                        } else {
                            cameraMessage.value = "Quad Bayer HDR: bracket capture failed (got ${bracketJpegs.size})"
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
                            endCamera2()
                            cameraMessage.value = "RAW capture failed"
                            done(emptyList())
                        }
                        return@launch
                    }

                    withContext(Dispatchers.Main) {
                        endCamera2()
                        cameraMessage.value = "Processing ${rawPaths.size} RAW frames..."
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
                                    saveJpegToGallery(bitmap, "quadbayer", result)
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
                                cameraMessage.value = "Quad Bayer processing failed"
                                done(emptyList())
                            }
                        }
                    } catch (e: Throwable) {
                        Log.e("CameraView", "Quad Bayer processing crash", e)
                        withContext(Dispatchers.Main) {
                            cameraMessage.value = "Quad Bayer error: ${e.message}"
                            done(emptyList())
                        }
                    }
                }
            } catch (e: Throwable) {
                Log.e("CameraView", "Quad Bayer capture failed", e)
                withContext(Dispatchers.Main) {
                    endCamera2()
                    cameraMessage.value = "Quad Bayer error: ${e.message}"
                    done(emptyList())
                }
            }
        }
    }

    // ── Lock exposure and white balance while a sphere is in progress ───
    // Claude: otherwise each frame is metered separately and the stitched sphere shows visible seams.
    reactive {
        val lock = sphereTargets().isNotEmpty()
        if (lock == sphereLocked) return@reactive
        sphereLocked = lock
        applyCameraOptions()
    }

    // ── Photos follow the phone's rotation; the preview stays with the portrait screen ──
    reactive {
        deviceRotation()()
        sphereTargets(); isSphere3d()
        imageCapture?.targetRotation = captureRotation()
        meterAnalysis?.targetRotation = captureRotation()
    }

    // ── Sphere ghost frames sync & overlay update ───────────────────────
    reactive {
        lastGhostFrames = sphereGhostFrames()
        val meterOn = sphereTargets().isNotEmpty() && !isSphere3d()
        parallaxActive.set(meterOn)
        if (!meterOn) ghostOverlay.setParallax(null, 0)
        ghostOverlay.update(lastGhostFrames, sphereTargets(), aimProgress, currentAzimuth, currentElevation, currentRoll, Surface.ROTATION_0, sphereFov().first, sphereFov().second)
    }

    // ── Shutter trigger observer ────────────────────────────────────────
    // Claude: trigger observers read everything but their trigger with .value; subscribing to a mode signal
    // would make switching modes fire a capture
    var isInitialRun = true
    reactive {
        shutterTrigger()
        if (isInitialRun) { isInitialRun = false; return@reactive }
        Log.d("CameraView", "Shutter trigger received")
        if (isQuadBayer.value) {
            Log.d("CameraView", "Quad Bayer mode — handled via quadBayerCaptureTrigger")
        } else if (isSpatial.value) {
            Log.d("CameraView", "Spatial mode — handled via spatialCaptureTrigger")
        } else if (isSphere3d.value) {
            Log.d("CameraView", "3D sphere mode — handled via sphere3dTrigger")
        } else if (isNightSight.value) {
            Log.d("CameraView", "Night sight mode — handled via nightSightCaptureTrigger")
        } else if (isFocusStacking.value) {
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
        if (isNightSight.value) {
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
        if (isFocusStacking.value) {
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
        if (isSpatial.value) {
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
        if (!isSphere3d.value) return@reactive
        if (sphereTargets.value.isNotEmpty()) { singleShotBusy = true; grabFillFrame.set(true) }
        else toggleSphere3dRecording()
    }

    // ── Star trails ─────────────────────────────────────────────────────
    // Claude: frames never touch disk; each is merged into one running "brightest so far" image and dropped
    fun startStarTrail(trail: NightSkyCapture) {
        val ic = imageCapture
        val control = currentCamera?.cameraControl
        if (ic == null || control == null || captureChainActive) { trail.running.value = false; return }
        captureChainActive = true
        val exposureNs = (trail.exposureSeconds.value * 1e9).toLong()
        val iso = trail.iso.value.toInt()
        // Claude: older trail fades to half over two minutes of shooting; 16-bit keeps such small steps from rounding away
        val fade = if (trail.comet.value) Math.pow(0.5, trail.exposureSeconds.value / 120.0) else 1.0
        val startMs = android.os.SystemClock.elapsedRealtime()
        trail.frameCount.value = 0; trail.elapsedSeconds.value = 0
        trail.previewPath.value = null; trail.resultPath.value = null
        Log.d("CameraView", "Star trail start: exposure=${exposureNs}ns iso=$iso fade=$fade")

        val executor = Executors.newSingleThreadExecutor()
        var stack: org.opencv.core.Mat? = null // only touched on executor
        var previewFile: File? = null

        fun finish() {
            val saved = try {
                stack?.let { acc ->
                    val out8 = org.opencv.core.Mat(); acc.convertTo(out8, org.opencv.core.CvType.CV_8UC3, 1.0 / 256)
                    val bitmap = Bitmap.createBitmap(out8.cols(), out8.rows(), Bitmap.Config.ARGB_8888)
                    org.opencv.android.Utils.matToBitmap(out8, bitmap)
                    out8.release()
                    saveJpegToGallery(bitmap, if (trail.composite.value) "composite" else "startrail").also { bitmap.recycle() }
                }
            } catch (e: Throwable) {
                Log.e("CameraView", "Star trail couldn't be saved", e); null
            } finally {
                stack?.release(); stack = null
            }
            executor.shutdown()
            mainExecutor.execute {
                starTrailOptions = null
                try { applyCameraOptions() } catch (_: Exception) {}
                captureChainActive = false
                trail.running.value = false
                trail.resultPath.value = saved
                Log.d("CameraView", "Star trail saved: $saved")
            }
        }

        fun takeNext() {
            ic.takePicture(executor, object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    // Claude: a frame that fails (out of memory, say) ends the trail and saves what's there so far
                    try { addFrame(image) } catch (e: Throwable) {
                        Log.e("CameraView", "Star trail frame failed, stopping", e)
                        finish()
                    }
                }
                fun addFrame(image: ImageProxy) {
                    val frame = image.use { img ->
                        val rgba = org.opencv.core.Mat()
                        val bitmap = img.toBitmap()
                        org.opencv.android.Utils.bitmapToMat(bitmap, rgba)
                        bitmap.recycle()
                        val rgb16 = org.opencv.core.Mat()
                        org.opencv.imgproc.Imgproc.cvtColor(rgba, rgba, org.opencv.imgproc.Imgproc.COLOR_RGBA2RGB)
                        rgba.convertTo(rgb16, org.opencv.core.CvType.CV_16UC3, 256.0)
                        rgba.release()
                        rotateUpright(rgb16, img.imageInfo.rotationDegrees)
                    }
                    val acc = stack
                    if (acc == null || acc.size() != frame.size()) { acc?.release(); stack = frame }
                    else {
                        if (fade < 1.0) org.opencv.core.Core.multiply(acc, org.opencv.core.Scalar.all(fade), acc)
                        org.opencv.core.Core.max(acc, frame, acc)
                        frame.release()
                    }

                    val small = org.opencv.core.Mat()
                    val scale = 640.0 / maxOf(stack!!.cols(), stack!!.rows())
                    org.opencv.imgproc.Imgproc.resize(stack, small, org.opencv.core.Size(), scale, scale, org.opencv.imgproc.Imgproc.INTER_AREA)
                    small.convertTo(small, org.opencv.core.CvType.CV_8UC3, 1.0 / 256)
                    val bitmap = Bitmap.createBitmap(small.cols(), small.rows(), Bitmap.Config.ARGB_8888)
                    org.opencv.android.Utils.matToBitmap(small, bitmap); small.release()
                    // Claude: a new name each time, so the image view doesn't show a cached copy
                    val file = File(androidContext.cacheDir, "startrail_preview_${System.currentTimeMillis()}.jpg")
                    java.io.FileOutputStream(file).use { bitmap.compress(Bitmap.CompressFormat.JPEG, 85, it) }
                    bitmap.recycle()
                    previewFile?.delete(); previewFile = file

                    mainExecutor.execute {
                        trail.frameCount.value += 1
                        trail.elapsedSeconds.value = ((android.os.SystemClock.elapsedRealtime() - startMs) / 1000).toInt()
                        trail.previewPath.value = file.absolutePath
                        if (trail.running.value && !viewDetached) takeNext() else executor.execute { finish() }
                    }
                }
                override fun onError(exc: ImageCaptureException) {
                    Log.e("CameraView", "Star trail frame failed, stopping", exc)
                    executor.execute { finish() }
                }
            })
        }

        starTrailOptions = buildMap {
            put(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
            put(CaptureRequest.SENSOR_EXPOSURE_TIME, exposureNs)
            put(CaptureRequest.SENSOR_SENSITIVITY, iso)
            put(CaptureRequest.CONTROL_AWB_LOCK, true)
            // Claude: in AF_MODE_AUTO the lens only moves when triggered, so it stays where continuous AF left it
            if (trail.composite.value) put(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_AUTO)
            else {
                put(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                put(CaptureRequest.LENS_FOCUS_DISTANCE, 0f) // infinity
            }
        }
        applyCameraOptions()?.addListener({ takeNext() }, mainExecutor)
    }

    fun startAstro(sky: NightSkyCapture) {
        val entry = currentEntry
        val manager = androidContext.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val cameraId = entry?.let { camera2IdFor(it, manager) }
        if (cameraId == null || captureChainActive) { sky.running.value = false; return }
        captureChainActive = true
        val exposureNs = (sky.exposureSeconds.value * 1e9).toLong()
        val iso = sky.iso.value.toInt()
        // Claude: RAW buffers come in sensor orientation; for a back camera, upright = sensor angle minus screen angle
        val sensorDegrees = manager.getCameraCharacteristics(cameraId).get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
        val screenDegrees = when (captureRotation()) {
            Surface.ROTATION_90 -> 90; Surface.ROTATION_180 -> 180; Surface.ROTATION_270 -> 270; else -> 0
        }
        val rotation = (sensorDegrees - screenDegrees + 360) % 360
        sky.frameCount.value = 0; sky.keptCount.value = 0; sky.meteorCount.value = 0; sky.elapsedSeconds.value = 0
        sky.previewPath.value = null; sky.resultPath.value = null
        Log.d("CameraView", "Astro start: camera=$cameraId exposure=${exposureNs}ns iso=$iso rotation=$rotation")
        // Claude: RAW frames come straight from Camera2
        beginCamera2()
        val startMs = android.os.SystemClock.elapsedRealtime()
        processingScope.launch {
            var saved: String? = null
            try {
                saved = captureAstro(
                    cameraId, exposureNs, iso, rotation,
                    AstroOptions(starFocus = sky.starFocus.value, keepMeteors = sky.keepMeteors.value),
                    keepGoing = { sky.running.value && !viewDetached },
                    orientation = { latestOrientation.get().let { it.first to it.second } },
                    onStatus = { message -> mainExecutor.execute { sky.status.value = message } },
                    onFrame = { progress ->
                        mainExecutor.execute {
                            sky.frameCount.value = progress.taken
                            sky.keptCount.value = progress.kept
                            sky.meteorCount.value = progress.meteors
                            sky.elapsedSeconds.value = ((android.os.SystemClock.elapsedRealtime() - startMs) / 1000).toInt()
                            progress.previewPath?.let { sky.previewPath.value = it }
                        }
                    },
                )
            } catch (e: Throwable) {
                Log.e("CameraView", "Astro capture failed", e)
            } finally {
                withContext(NonCancellable + Dispatchers.Main) {
                    endCamera2()
                    captureChainActive = false
                    sky.running.value = false
                    sky.status.value = null
                    // Claude: captureAstro deletes its last preview when it ends
                    sky.previewPath.value = null
                    sky.resultPath.value = saved
                    if (saved == null) cameraMessage.value = "Astro capture failed"
                    Log.d("CameraView", "Astro saved: $saved")
                }
            }
        }
    }

    // Claude: a tripod shows as almost no change in the gyro-based orientation over half a second
    var steadyPolling = false
    fun pollSteady(sky: NightSkyCapture, last: Pair<Float, Float>) {
        if (!sky.active.value || viewDetached) { steadyPolling = false; return }
        val now = latestOrientation.get().let { it.first to it.second }
        val steady = orientationChangeDeg(last, now) < 0.05f
        if (steady != sky.steady.value) sky.steady.value = steady
        submitAfterDelay(500) { pollSteady(sky, now) }
    }

    // Claude: the lens layout is fixed, so only turning the phone can change the advice
    var spatialRotation = -1
    fun pollSpatialHint() {
        if (!isSpatial.value || viewDetached) {
            spatialRotation = -1; spatialHint.value = null
            spatialLeftShot?.let { File(it).parentFile?.deleteRecursively() }
            spatialLeftShot = null
            return
        }
        val rotation = captureRotation()
        if (rotation != spatialRotation) {
            spatialRotation = rotation
            val manager = androidContext.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            val lenses = try { findStereoLenses(manager, rotation) } catch (e: Exception) { null }
            val upright = rotation == Surface.ROTATION_0 || rotation == Surface.ROTATION_180
            spatialBaseHint = when {
                lenses == null -> "One lens only: take the first photo, then slide the phone sideways for the second"
                lenses.sideBySide == null -> "This phone doesn't say where its lenses are: hold it so they sit side by side, not stacked"
                lenses.sideBySide -> "✓ Lenses side by side, ready for 3D"
                upright -> "Turn the phone sideways for 3D"
                else -> "Hold the phone upright for 3D"
            }
            if (spatialLeftShot == null) spatialHint.value = spatialBaseHint
        }
        submitAfterDelay(500) { pollSpatialHint() }
    }
    reactive {
        if (isSpatial() && spatialRotation == -1) pollSpatialHint()
    }

    if (nightSky != null) {
        reactive {
            if (!nightSky.active()) { nightSky.running.value = false; return@reactive }
            if (!steadyPolling) {
                steadyPolling = true
                pollSteady(nightSky, latestOrientation.get().let { it.first to it.second })
            }
            val info = Camera2CameraInfo.from(currentCamera?.cameraInfo ?: return@reactive)
            info.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)?.let { range ->
                nightSky.maxExposureSeconds.value = range.upper / 1e9f
                nightSky.exposureSeconds.value = nightSky.exposureSeconds.value.coerceAtMost(range.upper / 1e9f)
                Log.d("CameraView", "Star trail exposure range: ${range.lower}..${range.upper} ns")
            }
            info.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)?.let { range ->
                nightSky.maxIso.value = range.upper.toFloat()
                nightSky.iso.value = nightSky.iso.value.coerceAtMost(range.upper.toFloat())
            }
        }
        // Claude: stopping is picked up by the capture loop after the current frame
        reactive {
            if (!nightSky.running()) return@reactive
            if (nightSky.astro.value) startAstro(nightSky) else startStarTrail(nightSky)
        }
    }

    // ── Photo mode and the extra modes (long exposure, scan, magnify) ───
    if (extra != null && photo != null) {
        fun shoot(file: File, then: (Boolean) -> Unit) {
            val ic = imageCapture ?: return then(false)
            ic.takePicture(ImageCapture.OutputFileOptions.Builder(file).build(), mainExecutor, object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(output: ImageCapture.OutputFileResults) = then(true)
                override fun onError(exc: ImageCaptureException) {
                    Log.e("CameraView", "Shot failed", exc); then(false)
                }
            })
        }

        // Claude: exposure is locked so the frames match and can be merged
        fun burst(dir: File, count: Int, done: (List<String>) -> Unit) {
            val files = mutableListOf<String>()
            setExposureLock(true)
            fun finish(result: List<String>) { setExposureLock(false); captureProgress.value = null; done(result) }
            fun next() {
                if (files.size == count || viewDetached) return finish(files)
                captureProgress.value = files.size / count.toFloat()
                val file = File(dir, "%02d.jpg".format(files.size))
                shoot(file) { ok -> if (ok) { files += file.absolutePath; next() } else finish(emptyList()) }
            }
            next()
        }

        // ── Extra modes ──
        fun finishExtra(mode: ExtraMode, paths: List<String>) {
            captureChainActive = false
            extra.status.value = null
            if (paths.isEmpty()) cameraMessage.value = "${mode.label} capture failed"
            extra.onCaptured(mode, paths)
        }

        fun captureExtra(mode: ExtraMode) {
            if (captureChainActive) return
            captureChainActive = true
            val dir = File(androidContext.filesDir, "extra/${mode.key}/${System.currentTimeMillis()}")
            // Claude: only the newest capture of each mode is kept; its page reads the files
            val old = dir.parentFile?.listFiles()
            appScope.launch { old?.forEach { it.deleteRecursively() } }
            dir.mkdirs()
            val control = currentCamera?.cameraControl
            when (mode) {
                ExtraMode.LongExposure -> burst(dir, extra.longExposureFrames.value.toInt()) { finishExtra(mode, it) }
                ExtraMode.Document -> {
                    val file = File(dir, "page.jpg")
                    shoot(file) { ok -> finishExtra(mode, if (ok) listOf(file.absolutePath) else emptyList()) }
                }
                ExtraMode.Magnify -> {
                    if (imageCapture == null) return finishExtra(mode, emptyList())
                    extra.status.value = "Recording 5 s — keep still"
                    setExposureLock(true)
                    // Claude: focus is locked too, or its small corrections would be magnified along with the subject
                    val center = previewView.meteringPointFactory.createPoint(previewView.width / 2f, previewView.height / 2f)
                    control?.startFocusAndMetering(androidx.camera.core.FocusMeteringAction.Builder(center).disableAutoCancel().build())
                    onMagnifyRecorded = { recorded ->
                        setExposureLock(false)
                        control?.cancelFocusAndMetering()
                        finishExtra(mode, recorded?.let { listOf(File(it, "frames.txt").absolutePath) } ?: emptyList())
                    }
                    val rec = MagnifyRecorder(dir)
                    submitAfterDelay(800) { magnifyRecorder.set(rec) }
                    // Claude: no analysis stream (some lens combinations have no room for it) means no frames arrive
                    submitAfterDelay(8000) {
                        if (magnifyRecorder.compareAndSet(rec, null)) onMagnifyRecorded(null)
                    }
                }
            }
        }

        var extraInitial = true
        reactive {
            extra.trigger()
            if (extraInitial) { extraInitial = false; return@reactive }
            captureExtra(extra.mode.value ?: return@reactive)
        }

        // ── Photo mode ──
        // Claude: off only in the tripod modes, where nothing shakes
        reactive {
            gyroWanted = nightSky?.active() != true && timelapse?.active() != true && extra.mode() == null && !(photo.active() && !photo.deblur())
            updateSensors()
        }

        /** Frees the camera for the next photo and processes this one's [paths] in the background with [work]. */
        fun processPhoto(dir: File, paths: List<String>, work: (List<String>) -> String?) {
            captureChainActive = false
            if (paths.isEmpty()) {
                cameraMessage.value = "Photo failed"
                appScope.launch { dir.deleteRecursively() }
                return
            }
            backgroundJobs.value += 1
            // Claude: only a photo taken in the activity another app is waiting on goes back to it
            val requester = kiteContext.activityOrNull?.takeIf { captureRequested.value }
            appScope.launch {
                var saved: String? = null
                try {
                    saved = photoQueue.withLock { work(paths) }
                } catch (e: Throwable) {
                    Log.e("CameraView", "Photo processing failed", e)
                } finally {
                    dir.deleteRecursively()
                    withContext(NonCancellable + Dispatchers.Main) {
                        backgroundJobs.value -= 1
                        val result = saved
                        if (result == null) cameraMessage.value = "Photo couldn't be saved"
                        // Claude: the work functions return their cache copy in cacheDir, which outlives dir
                        else if (requester != null && requester === AndroidAppContext.activityCtx && File(result).isFile) {
                            deliverCapturedPhoto(result)
                        }
                    }
                }
            }
        }

        /**
         * Takes the photo with Camera2 as a DNG plus a JPEG into [dir], both saved to the gallery, and returns `true`;
         * returns `false` when this camera can't give RAW.
         */
        fun shootRaw(dir: File): Boolean {
            val entry = currentEntry ?: return false
            val manager = androidContext.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            val cameraId = camera2IdFor(entry, manager) ?: return false
            if (!QuadBayerEngine.detectRawCapability(manager, cameraId).supportsRaw) {
                cameraMessage.value = "This camera has no RAW, so it's a JPEG only"
                return false
            }
            val chars = manager.getCameraCharacteristics(cameraId)
            val sensorDegrees = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
            val screenDegrees = captureRotation() * 90
            val rotation = if (chars.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_FRONT)
                (sensorDegrees + screenDegrees) % 360 else (sensorDegrees - screenDegrees + 360) % 360
            val options = cameraOptions()
            // Claude: CameraX 1.4 can't capture RAW
            beginCamera2()
            // Claude: not cancelled on leaving, so the photo still gets processed
            appScope.launch {
                val files = try { captureRawPhoto(manager, cameraId, dir, rotation, options) } catch (e: Throwable) {
                    Log.e("CameraView", "RAW photo failed", e); null
                }
                withContext(NonCancellable + Dispatchers.Main) {
                    endCamera2()
                    processPhoto(dir, files?.map { it.path } ?: emptyList()) { (jpeg, dng) ->
                        saveDngToGallery(File(dng), "photo")
                        saveFileToGallery(jpeg, "photo")
                    }
                }
            }
            return true
        }

        fun capturePhoto() {
            if (captureChainActive) return
            captureChainActive = true
            val dir = File(androidContext.filesDir, "photo/${System.currentTimeMillis()}").also { it.mkdirs() }
            if (photoRaw.value && shootRaw(dir)) return
            val ic = imageCapture
            val control = currentCamera?.cameraControl
            val zoom = photo.zoom.value
            when {
                photo.flash.value && photo.flashFusion.value -> {
                    val ambient = File(dir, "ambient.jpg"); val flash = File(dir, "flash.jpg")
                    ic?.flashMode = ImageCapture.FLASH_MODE_OFF
                    shoot(ambient) { ok ->
                        if (!ok) return@shoot processPhoto(dir, emptyList()) { null }
                        ic?.flashMode = ImageCapture.FLASH_MODE_ON
                        shoot(flash) { ok2 ->
                            ic?.flashMode = ImageCapture.FLASH_MODE_OFF
                            processPhoto(dir, if (ok2) listOf(ambient.path, flash.path) else emptyList()) { flashFusion(it, 0.8) }
                        }
                    }
                }
                photo.flash.value -> {
                    val file = File(dir, "photo.jpg")
                    ic?.flashMode = ImageCapture.FLASH_MODE_ON
                    shoot(file) { ok ->
                        ic?.flashMode = ImageCapture.FLASH_MODE_OFF
                        processPhoto(dir, if (ok) listOf(file.path) else emptyList()) { saveFileToGallery(it[0], "photo") }
                    }
                }
                zoom > 1f && photo.superZoom.value -> {
                    // Claude: shot unzoomed, so the merge sees the sensor's real pixels, then cropped by the merge
                    val run = {
                        burst(dir, 8) { paths ->
                            control?.setZoomRatio(zoom)
                            processPhoto(dir, paths) { mergeBurst(it, zoom.toDouble(), 0.6, "photo") }
                        }
                    }
                    if (control != null) control.setZoomRatio(1f).addListener(run, mainExecutor) else run()
                }
                photo.merge.value -> burst(dir, 5) { paths ->
                    processPhoto(dir, paths) { mergeBurst(it, 1.0, 0.2, "photo") }
                }
                photo.deblur.value -> {
                    val file = File(dir, "photo.jpg")
                    captureWithGyro(file) { ok -> processPhoto(dir, if (ok) listOf(file.path) else emptyList()) { gyroDeblur(it[0]) } }
                }
                else -> {
                    val file = File(dir, "photo.jpg")
                    shoot(file) { ok -> processPhoto(dir, if (ok) listOf(file.path) else emptyList()) { saveFileToGallery(it[0], "photo") } }
                }
            }
        }

        var photoInitial = true
        reactive {
            photo.trigger()
            if (photoInitial) { photoInitial = false; return@reactive }
            capturePhoto()
        }

        var scanInitial = true
        reactive {
            photo.scanTrigger()
            if (scanInitial) { scanInitial = false; return@reactive }
            captureExtra(ExtraMode.Document)
        }

        reactive {
            val zoom = if (photo.active()) photo.zoom() else 1f
            currentCamera?.cameraControl?.setZoomRatio(zoom)
        }

        if (pro != null) reactive {
            pro.on(); pro.shutter(); pro.iso(); pro.whiteBalance(); pro.focus(); pro.shutterStops(); pro.isoStops(); photo.active()
            applyCameraOptions()
        }
    }

    // ── Timelapse and hyperlapse ────────────────────────────────────────
    if (timelapse != null) {
        /** Takes one upright frame of about 2000 px into [file]; [then] gets whether it worked. */
        fun timelapseFrame(file: File, then: (Boolean) -> Unit) {
            val ic = imageCapture ?: return then(false)
            ic.takePicture(mainExecutor, object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    val rotation = image.imageInfo.rotationDegrees
                    val bytes = image.use { val b = it.planes[0].buffer; ByteArray(b.remaining()).also(b::get) }
                    processingScope.launch {
                        val ok = try {
                            // Claude: half the sensor's size is plenty for video and decodes much faster
                            val raw = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, BitmapFactory.Options().apply { inSampleSize = 2 })
                            val upright = if (rotation == 0) raw else Bitmap.createBitmap(
                                raw, 0, 0, raw.width, raw.height, Matrix().apply { postRotate(rotation.toFloat()) }, true
                            ).also { raw.recycle() }
                            java.io.FileOutputStream(file).use { upright.compress(Bitmap.CompressFormat.JPEG, 90, it) }
                            upright.recycle()
                            true
                        } catch (e: Exception) {
                            Log.e("CameraView", "Timelapse frame failed", e); false
                        }
                        withContext(Dispatchers.Main) { then(ok) }
                    }
                }
                override fun onError(exc: ImageCaptureException) {
                    Log.e("CameraView", "Timelapse frame failed", exc); then(false)
                }
            })
        }

        fun runTimelapse() {
            if (captureChainActive || imageCapture == null) { timelapse.running.value = false; return }
            captureChainActive = true
            val root = File(androidContext.filesDir, "timelapse")
            // Claude: only the newest capture is kept; its page reads the files
            val old = root.listFiles()
            appScope.launch { old?.forEach { it.deleteRecursively() } }
            val dir = File(root, System.currentTimeMillis().toString()).also { it.mkdirs() }
            val hyperlapse = timelapse.hyperlapse.value
            val intervalMs = if (hyperlapse) 500L else timelapse.intervalSeconds.value * 1000L
            val frames = mutableListOf<String>()
            val startMs = android.os.SystemClock.elapsedRealtime()
            timelapse.frameCount.value = 0
            timelapse.elapsedSeconds.value = 0
            previewView.keepScreenOn = true
            processingScope.launch(Dispatchers.Main) {
                var nextMs = startMs
                while (timelapse.running.value && !viewDetached) {
                    val now = android.os.SystemClock.elapsedRealtime()
                    timelapse.elapsedSeconds.value = ((now - startMs) / 1000).toInt()
                    // Claude: short waits so a press of the shutter stops it promptly even at long intervals
                    if (now < nextMs) { delay(minOf(nextMs - now, 250L)); continue }
                    // Claude: a slow frame pushes the schedule back rather than firing a catch-up burst
                    nextMs = maxOf(nextMs + intervalMs, now)
                    val file = File(dir, "%05d.jpg".format(frames.size))
                    val ok = kotlin.coroutines.suspendCoroutine { cont -> timelapseFrame(file) { cont.resumeWith(Result.success(it)) } }
                    if (ok) { frames += file.path; timelapse.frameCount.value = frames.size }
                }
                previewView.keepScreenOn = false
                captureChainActive = false
                timelapse.running.value = false
                if (frames.size >= 2) timelapse.onCaptured(frames.toList(), hyperlapse)
                else { cameraMessage.value = "A timelapse needs at least two frames"; appScope.launch { dir.deleteRecursively() } }
            }
        }

        reactive { if (timelapse.running()) runTimelapse() }
    }

    // ── Quad Bayer capture trigger observer ────────────────────────────
    var qbInitial = true
    reactive {
        quadBayerCaptureTrigger()
        if (qbInitial) { qbInitial = false; return@reactive }
        if (isQuadBayer.value) {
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
        private val density = resources.displayMetrics.density
        private val dimPaint = Paint().apply { color = 0x8C000000.toInt(); style = Paint.Style.FILL; isAntiAlias = true }
        private val coverEdgePaint = Paint().apply {
            color = 0x99FFFFFF.toInt(); style = Paint.Style.STROKE; strokeWidth = 1.5f * density; isAntiAlias = true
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
        private val screenPoint = FloatArray(2)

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
            invalidate()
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

            // Dim what no earlier frame covers yet, and outline the covered area's edge
            val fF = FloatArray(3); val fR = FloatArray(3); val fD = FloatArray(3); val v = FloatArray(3)
            if (frames.isNotEmpty()) {
                val pad = 10 * density
                val uncovered = Path().apply { addRect(-pad, -pad, w + pad, h + pad, Path.Direction.CW) }
                val cam = Array(4) { FloatArray(3) }
                for (frame in frames) {
                    forward(frame.azimuth, frame.pitch, fF); rightAndDown(frame.azimuth, frame.pitch, frame.roll, fR, fD)
                    for ((i, c) in listOf(-1 to -1, 1 to -1, 1 to 1, -1 to 1).withIndex()) {
                        for (k in 0..2) v[k] = fF[k] + c.first * tanH * fR[k] + c.second * tanV * fD[k]
                        cam[i][0] = dot(v, camR); cam[i][1] = dot(v, camD); cam[i][2] = dot(v, camF)
                    }
                    // Claude: clip the frame against a plane just in front of the lens so frames partly behind
                    // the camera still shade correctly instead of projecting through infinity
                    val near = 0.05f
                    val framePath = Path()
                    var points = 0
                    fun add(x: Float, y: Float, z: Float) {
                        val sx = w / 2f + x / z * pixelsPerTan; val sy = h / 2f + y / z * pixelsPerTan
                        if (points++ == 0) framePath.moveTo(sx, sy) else framePath.lineTo(sx, sy)
                    }
                    for (i in 0..3) {
                        val a = cam[i]; val b = cam[(i + 1) % 4]
                        if (a[2] > near) add(a[0], a[1], a[2])
                        if ((a[2] > near) != (b[2] > near)) {
                            val t = (near - a[2]) / (b[2] - a[2])
                            add(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), near)
                        }
                    }
                    if (points < 3) continue
                    framePath.close()
                    uncovered.op(framePath, Path.Op.DIFFERENCE)
                }
                canvas.drawPath(uncovered, dimPaint)
                canvas.drawPath(uncovered, coverEdgePaint)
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
                    val path = Path()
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

/** Whether the camera preview is on screen, so the volume buttons take photos instead of changing the volume. */
internal var cameraOpen = false

/** Draws a rule-of-thirds grid and a level line that turns green when the phone is straight. */
private class GridLevelView(context: Context) : View(context) {
    var on = false
        set(value) { field = value; invalidate() }
    // Claude: the world's up direction in phone coordinates (x right, y up, z out of the screen)
    private var upX = 0f; private var upY = 1f; private var upZ = 0f
    private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0x80FFFFFF.toInt(); strokeWidth = 2f }
    private val level = Paint(Paint.ANTI_ALIAS_FLAG).apply { strokeWidth = 5f }

    fun setUp(x: Float, y: Float, z: Float) {
        upX = x; upY = y; upZ = z
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        if (!on) return
        val w = width.toFloat(); val h = height.toFloat()
        for (i in 1..2) {
            canvas.drawLine(w * i / 3, 0f, w * i / 3, h, line)
            canvas.drawLine(0f, h * i / 3, w, h * i / 3, line)
        }
        // Claude: pointing at the floor or sky there's no horizon to level against
        if (kotlin.math.abs(upZ) > 0.8f) return
        val degrees = Math.toDegrees(kotlin.math.atan2(upX, upY).toDouble())
        val offStraight = degrees - Math.round(degrees / 90.0) * 90.0
        level.color = if (kotlin.math.abs(offStraight) < 1.0) 0xFF4CAF50.toInt() else 0xFFFFFFFF.toInt()
        // Claude: the horizon runs across the up direction; screen y points down, hence the sign flips
        val norm = kotlin.math.hypot(upX, upY)
        val dx = upY / norm; val dy = upX / norm
        val half = w * 0.15f
        canvas.drawLine(w / 2 - dx * half, h / 2 - dy * half, w / 2 + dx * half, h / 2 + dy * half, level)
    }
}

/**
 * Draws a brightness histogram in the top-left corner, stripes over over-exposed parts of the preview, and
 * focus-peaking dots over in-focus edges.
 */
private class ExposureAidsView(context: Context) : View(context) {
    private var histogram: IntArray? = null
    private var clipped: BooleanArray? = null
    private var gridW = 0; private var gridH = 0; private var rotation = 0
    private var peaking: BooleanArray? = null
    private var peakingW = 0; private var peakingH = 0; private var peakingRotation = 0
    private var stripePhase = 0f
    private val density = context.resources.displayMetrics.density
    private val panel = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0x88000000.toInt() }
    private val bars = Paint().apply { color = 0xDDFFFFFF.toInt() }
    private val clippedBars = Paint().apply { color = 0xFFFF5252.toInt() }
    private val stripes = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xCCFFFFFF.toInt(); strokeWidth = 3 * density }
    private val peakingPaint = Paint().apply { color = 0xDDFF2D95.toInt() }
    val showing get() = histogram != null || clipped != null
    val peakingShown get() = peaking != null

    fun update(histogram: IntArray?, clipped: BooleanArray?, gridW: Int, gridH: Int, rotation: Int) {
        this.histogram = histogram; this.clipped = clipped
        this.gridW = gridW; this.gridH = gridH; this.rotation = rotation
        // Claude: the stripes creep along each update so they read as moving, like a camcorder's zebras
        stripePhase = (stripePhase + 4 * density) % (12 * density)
        invalidate()
    }

    fun updatePeaking(sharp: BooleanArray?, gridW: Int, gridH: Int, rotation: Int) {
        peaking = sharp; peakingW = gridW; peakingH = gridH; peakingRotation = rotation
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        clipped?.let { drawZebras(canvas, maskPath(it, gridW, gridH, rotation)) }
        peaking?.let { canvas.drawPath(maskPath(it, peakingW, peakingH, peakingRotation), peakingPaint) }
        histogram?.let { drawHistogram(canvas, it) }
    }

    /** Returns the cells of the [gridW] × [gridH] [mask], measured on a buffer turned [rotation] from the screen, as screen rectangles. */
    private fun maskPath(mask: BooleanArray, gridW: Int, gridH: Int, rotation: Int): Path {
        val w = width.toFloat(); val h = height.toFloat()
        val turned = rotation == 90 || rotation == 270
        val rw = if (turned) gridH else gridW
        val rh = if (turned) gridW else gridH
        // Claude: the preview scales its image to cover the view and crops the rest, so one scale fits both axes
        val scale = maxOf(w / rw, h / rh)
        val offX = (w - rw * scale) / 2; val offY = (h - rh * scale) / 2
        val path = Path()
        for (gy in 0 until gridH) for (gx in 0 until gridW) {
            if (!mask[gy * gridW + gx]) continue
            val (rx, ry) = when (rotation) {
                90 -> (gridH - 1 - gy) to gx
                180 -> (gridW - 1 - gx) to (gridH - 1 - gy)
                270 -> gy to (gridW - 1 - gx)
                else -> gx to gy
            }
            path.addRect(offX + rx * scale, offY + ry * scale, offX + (rx + 1) * scale, offY + (ry + 1) * scale, Path.Direction.CW)
        }
        return path
    }

    private fun drawZebras(canvas: Canvas, path: Path) {
        if (path.isEmpty) return
        val w = width.toFloat(); val h = height.toFloat()
        canvas.save()
        canvas.clipPath(path)
        val gap = 12 * density
        var x = -h + stripePhase
        while (x < w) { canvas.drawLine(x, h, x + h, 0f, stripes); x += gap }
        canvas.restore()
    }

    private fun drawHistogram(canvas: Canvas, counts: IntArray) {
        val left = 16 * density; val top = 16 * density
        val pw = 128 * density; val ph = 56 * density; val pad = 4 * density
        canvas.drawRoundRect(left, top, left + pw, top + ph, 6 * density, 6 * density, panel)
        // Claude: a square root keeps a big patch of one tone from flattening everything else
        val peak = kotlin.math.sqrt(counts.max().toFloat()).coerceAtLeast(1f)
        val barW = (pw - 2 * pad) / counts.size
        for (i in counts.indices) {
            val bh = (ph - 2 * pad) * kotlin.math.sqrt(counts[i].toFloat()) / peak
            val x = left + pad + i * barW
            canvas.drawRect(x, top + ph - pad - bh, x + barW, top + ph - pad, if (i == counts.lastIndex) clippedBars else bars)
        }
    }
}
