package com.kf7mxe.prescent.views

enum class QuadBayerAlgorithm(val label: String, val description: String) {
    BIN_TO_BAYER("Bin-to-Bayer", "Average 2×2 same-color clusters for best SNR, half resolution"),
    FULL_REMOSAIC("Full Remosaic", "One pixel per 2×2 cluster preserves detail, full resolution"),
    EDGE_GUIDED("Edge-Guided", "Adaptive per cluster: bin in smooth areas, remosaic at edges")
}

/**
 * Describes how one bracket of an HDR set was shot.
 *
 * @property whiteBalance the camera's red, green and blue gains, or `null` to estimate them from the image.
 */
data class BracketInfo(val exposureTimeNs: Long, val iso: Int, val whiteBalance: List<Double>?)

data class QuadBayerOptions(
    val algorithm: QuadBayerAlgorithm = QuadBayerAlgorithm.FULL_REMOSAIC,
    val frameCount: Int = 2,
    val denoise: Boolean = true,
    val pipeToHdr: Boolean = false,
    val pipeToNightSight: Boolean = false,
    val saveDng: Boolean = false,
    val smartSelection: Boolean = false,
    /** When set, brightness is kept as captured instead of auto-exposed, and the exposure is written to the JPEG's EXIF. */
    val bracket: BracketInfo? = null,
)

expect suspend fun processQuadBayer(
    rawFiles: List<String>,
    options: QuadBayerOptions = QuadBayerOptions(),
    maxPreviewSize: Int = 0
): String?
