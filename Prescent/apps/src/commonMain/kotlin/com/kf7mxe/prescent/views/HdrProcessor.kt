package com.kf7mxe.prescent.views

import kotlinx.serialization.Serializable

// All tuning knobs for processHdr; maxSize (full-size vs preview) stays a separate argument.
@Serializable
data class HdrSettings(
    val algorithm: String,
    val alignment: String,
    val contrastWeight: Float = 1.0f,
    val saturationWeight: Float = 1.0f,
    val exposureWeight: Float = 0.0f,
    /** Display gamma the radiance-map tone mappers (Reinhard, Drago, Mantiuk, Fattal, iCam06, Durand, Hybrid) encode with; fusion algorithms ignore it. */
    val gamma: Float = 2.2f,
    val intensity: Float = 0.0f,
    val lightAdaptation: Float = 0.0f,
    val colorAdaptation: Float = 0.0f,
    val dragoBias: Float = 0.85f,
    val mantiukScale: Float = 0.75f,
    val ghostingStrength: Float = 0.0f,
    val cropAfterAlignment: Boolean = false,
    val fattalAlpha: Float = 0.1f,
    val fattalBeta: Float = 0.9f,
    val fattalColorSaturation: Float = 0.5f,
    val icam06ChromaticAdaptation: Float = 1.0f,
    val icam06LocalAdaptation: Float = 1.0f,
    val surrealAmount: Float = 0.5f,
    val pyramidNoiseStrength: Float = 1.0f,
    // Pre-processing per-frame
    val enableHotPixelFix: Boolean = false,
    /** Undoes each frame's shake from the gyroscope trace saved next to it, when there is one. */
    val enableShakeFix: Boolean = true,
    val enableCACorrection: Boolean = false,
    val enableLensCorrection: Boolean = false,
    // Post-processing on result
    val enableSmartNR: Boolean = false,
    val enableContrastSharpening: Boolean = false,
    val smartFrameSelection: Boolean = false,
    // New algorithms
    val guidedFusionLevels: Int = 4,
    val guidedFusionSigmaColor: Float = 30.0f,
    val guidedFusionSigmaSpace: Float = 30.0f,
    val retinexSigma: Float = 30.0f,
    val retinexCompression: Float = 0.5f,
    val retinexGamma: Float = 0.8f,
    val saliencyWeight: Float = 0.4f,
    // Pre/post steps
    val enableJointDenoise: Boolean = false,
    val enableDehaze: Boolean = false,
    val dehazePatchSize: Int = 15,
    val dehazeOmega: Float = 0.95f,
    val superResolutionScale: Int = 0,
    val artisticEffect: String = "None",
    val artisticOrtonBlurRadius: Int = 15,
    val artisticOrtonOpacity: Float = 0.4f,
    val artisticMiniatureFocusY: Float = 0.5f,
    val artisticMiniatureBlurHeight: Float = 0.3f,
    val artisticBokehRadius: Int = 25,
)

expect suspend fun processHdr(
    images: List<String>,
    settings: HdrSettings,
    maxSize: Int = 0,
): String?

/**
 * Renders [images] with each of [algorithms] (the rest of [settings] shared) at up to [maxSize] pixels, doing the
 * decode and alignment work only once, and reports each result's file path, or `null` on failure, to [onResult]
 * as it finishes.
 */
expect suspend fun previewHdrAlgorithms(
    images: List<String>,
    settings: HdrSettings,
    maxSize: Int,
    algorithms: List<String>,
    onResult: (algorithm: String, path: String?) -> Unit,
)
