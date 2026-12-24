package com.kf7mxe.prescent.views

actual suspend fun processSpatial(
    images: List<String>,
    maxPreviewSize: Int,
    rotation: Int,
    portraitFocus: Float,
    portraitBlur: Float,
): SpatialResult? {
    println("Spatial processing not yet available on iOS")
    return null
}
