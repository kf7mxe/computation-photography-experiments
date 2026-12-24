package com.kf7mxe.prescent.views

actual suspend fun processHdr(
    images: List<String>,
    settings: HdrSettings,
    maxSize: Int
): String? = null

actual suspend fun previewHdrAlgorithms(
    images: List<String>,
    settings: HdrSettings,
    maxSize: Int,
    algorithms: List<String>,
    onResult: (algorithm: String, path: String?) -> Unit,
) {}
