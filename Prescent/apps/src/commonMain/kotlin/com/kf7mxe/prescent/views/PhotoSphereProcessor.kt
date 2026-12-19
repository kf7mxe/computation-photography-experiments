package com.kf7mxe.prescent.views

expect suspend fun processPhotoSphere(
    images: List<String>,
    orientations: List<SphereOrientation> = listOf(),
    maxPreviewSize: Int = 0,
    parallaxCorrection: Boolean = false
): String?
