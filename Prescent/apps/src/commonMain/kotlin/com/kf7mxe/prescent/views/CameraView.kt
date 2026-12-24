package com.kf7mxe.prescent.views

import com.lightningkite.kiteui.views.ElementWriter
import com.lightningkite.reactive.core.Signal

expect fun ElementWriter.cameraView(
    shutterTrigger: Signal<Int>,
    onImagesCaptured: (List<String>) -> Unit,
    bracketCount: Signal<Int>,
    evOffset: Signal<Float>,
    isHdrMode: Signal<Boolean>,
    cameraLens: Signal<Int>,
    onCameraLabels: ((List<String>) -> Unit)? = null,
    isNightSight: Signal<Boolean> = Signal(false),
    nightSightFrameCount: Signal<Int> = Signal(8),
    nightSightCaptureTrigger: Signal<Int> = Signal(0),
    onNightSightCaptured: ((List<String>) -> Unit)? = null,
    isFocusStacking: Signal<Boolean> = Signal(false),
    focusStackFrameCount: Signal<Int> = Signal(6),
    focusStackCaptureTrigger: Signal<Int> = Signal(0),
    onFocusStackCaptured: ((List<String>) -> Unit)? = null,
    isSpatial: Signal<Boolean> = Signal(false),
    spatialCaptureTrigger: Signal<Int> = Signal(0),
    onSpatialCaptured: ((List<String>) -> Unit)? = null,
    spatialHint: Signal<String?> = Signal(null),
    isSphere3d: Signal<Boolean> = Signal(false),
    sphere3dTrigger: Signal<Int> = Signal(0),
    sphere3dProgress: Signal<Float> = Signal(0f),
    sphere3dTooFast: Signal<Boolean> = Signal(false),
    onSphere3dCaptured: ((String, Float) -> Unit)? = null,
    // Photo Sphere — fires live (azimuth, pitch) updates for guidance overlay
    onSphereOrientationUpdate: ((Pair<Float, Float>) -> Unit)? = null,
    onSphereFrameOrientation: ((Float, Float, Float) -> Unit)? = null,
    sphereTargets: Signal<List<SphereTarget>> = Signal(emptyList()),
    sphereFov: Signal<Pair<Float, Float>> = Signal(60f to 45f),
    sphereAutoCapture: Signal<Boolean> = Signal(false),
    sphereGhostFrames: Signal<List<SphereGhostFrame>> = Signal(emptyList()),
    nightSky: NightSkyCapture? = null,
    extra: ExtraCapture? = null,
    photo: PhotoOptions? = null,
    isQuadBayer: Signal<Boolean> = Signal(false),
    quadBayerFrameCount: Signal<Int> = Signal(3),
    quadBayerAlgorithm: Signal<QuadBayerAlgorithm> = Signal(QuadBayerAlgorithm.FULL_REMOSAIC),
    quadBayerCaptureTrigger: Signal<Int> = Signal(0),
    quadBayerPipeToHdr: Signal<Boolean> = Signal(false),
    quadBayerPipeToNightSight: Signal<Boolean> = Signal(false),
    quadBayerSaveDng: Signal<Boolean> = Signal(false),
    quadBayerSmartSelection: Signal<Boolean> = Signal(false),
    onQuadBayerCaptured: ((List<String>) -> Unit)? = null,
    pro: ProControls? = null,
    timelapse: TimelapseCapture? = null,
    photoRaw: Signal<Boolean> = Signal(false),
)

/** The latest short notice from the camera, such as a failed capture; the camera page shows it briefly as a banner. */
val cameraMessage = Signal<String?>(null)

/** How far the current multi-shot capture has got, from `0` to `1`, or `null` when none is running. */
val captureProgress = Signal<Float?>(null)

/** Exposure compensation the user picked after tapping to focus, in EV; multi-shot modes bracket around it. */
val exposureBias = Signal(0f)

/** Whether the exposure slider is showing; the camera shows it after a tap to focus. */
val exposureSliderShown = Signal(false)

/** Counts presses of the phone's volume buttons while the camera is open, which take a photo like the shutter. */
val volumeShutterPresses = Signal(0)

/** Whether the rule-of-thirds grid and level are drawn over the preview. */
val showGrid = Signal(false)

/** Whether the user refused camera access. */
val cameraDenied = Signal(false)

/** Counts requests to ask for camera access again, from the camera page's "Allow camera" button. */
val cameraPermissionRetries = Signal(0)

/** Photos still being processed in the background, across all modes. */
val backgroundJobs = Signal(0)

/** Whether the live histogram is drawn over the preview. */
val showHistogram = Signal(false)

/** Whether over-exposed areas of the preview are striped. */
val showZebras = Signal(false)
