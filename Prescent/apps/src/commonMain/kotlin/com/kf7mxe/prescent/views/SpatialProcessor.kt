package com.kf7mxe.prescent.views

data class SpatialResult(
    val sideBySidePath: String?,
    val depthMapPath: String?,
    val anaglyphPath: String?,
    /** The left eye with its background blurred by the measured depth, or `null` when depth couldn't be measured. */
    val portraitPath: String? = null,
    /** Explains why the pair likely has little or wrong 3D, or `null` when nothing looked off. */
    val warning: String? = null,
)

expect suspend fun processSpatial(
    images: List<String>,
    maxPreviewSize: Int = 0,
    rotation: Int = 0,
    portraitFocus: Float = 0.2f,
    portraitBlur: Float = 0.5f,
): SpatialResult?
