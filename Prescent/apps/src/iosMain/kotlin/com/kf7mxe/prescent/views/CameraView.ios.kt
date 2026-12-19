package com.kf7mxe.prescent.views

import com.lightningkite.kiteui.views.ElementWriter
import com.lightningkite.kiteui.views.direct.text
import com.lightningkite.reactive.core.Signal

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
    text("Camera View (iOS — coming soon)")
}
