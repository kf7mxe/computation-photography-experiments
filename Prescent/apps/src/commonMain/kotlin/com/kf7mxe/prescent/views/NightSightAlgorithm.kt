package com.kf7mxe.prescent.views

enum class NightSightAlgorithm(
    val label: String,
    val description: String,
    val supportsLuckyPreFilter: Boolean = true
) {
    AVERAGE("Average", "Mean of aligned frames — simple noise reduction"),
    MEDIAN("Median", "Element-wise median — rejects outliers (moving objects, people)"),
    LAPLACIAN("Laplacian Pyramid", "Multi-scale blend that rejects outliers separately at every detail level", supportsLuckyPreFilter = false),
    SIGMA_CLIP("Sigma Clip", "Mean after discarding samples beyond 2σ — cleans hot pixels and passing objects without the softness of a median", supportsLuckyPreFilter = true)
}
