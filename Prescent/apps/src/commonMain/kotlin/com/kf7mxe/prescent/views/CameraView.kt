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
    isQuadBayer: Signal<Boolean> = Signal(false),
    quadBayerFrameCount: Signal<Int> = Signal(3),
    quadBayerAlgorithm: Signal<QuadBayerAlgorithm> = Signal(QuadBayerAlgorithm.FULL_REMOSAIC),
    quadBayerCaptureTrigger: Signal<Int> = Signal(0),
    quadBayerPipeToHdr: Signal<Boolean> = Signal(false),
    quadBayerPipeToNightSight: Signal<Boolean> = Signal(false),
    quadBayerSaveDng: Signal<Boolean> = Signal(false),
    quadBayerSmartSelection: Signal<Boolean> = Signal(false),
    onQuadBayerCaptured: ((List<String>) -> Unit)? = null
)
