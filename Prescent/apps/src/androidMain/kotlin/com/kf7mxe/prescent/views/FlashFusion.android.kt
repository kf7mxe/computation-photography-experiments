package com.kf7mxe.prescent.views

import android.util.Log
import org.opencv.core.*
import org.opencv.imgproc.Imgproc

private const val TAG = "FlashFusion"

/**
 * Saves to the gallery the ambient photo `paths[0]` with its noise removed and [detail] (0 to 1) of the fine
 * detail of the flash photo `paths[1]` added, after Petschnigg et al.'s flash/no-flash photography, and returns
 * its path, or `null` on failure.
 *
 * The colours and lighting stay those of the ambient photo. Flash shadows and flash glare carry no useful detail,
 * so the ambient photo is used alone there.
 */
internal fun flashFusion(paths: List<String>, detail: Double): String? {
    val ambient8 = loadUpright(paths[0], 0, 0) ?: return null
    var flash8 = loadUpright(paths[1], 0, 0) ?: return null
    if (flash8.size() != ambient8.size()) flash8 = Mat().also { Imgproc.resize(flash8, it, ambient8.size()) }
    // Claude: the two shots are ~half a second apart, so the flash photo is warped onto the ambient one
    val h = homography(flash8, ambient8)
    if (h != null) { Imgproc.warpPerspective(flash8, flash8, h, ambient8.size(), Imgproc.INTER_LINEAR, Core.BORDER_REFLECT); h.release() }
    else Log.w(TAG, "Couldn't align the flash photo; using it as is")

    val ambient = ambient8.toLinear(); val flash = flash8.toLinear()
    val flashLum = flash.luminance()
    val guide = Mat(); Core.pow(flashLum, 1 / 2.2, guide)
    val radius = maxOf(4, ambient.cols() / 200)

    // Claude: the flash photo's clean edges steer the smoothing of the noisy ambient photo
    val ambientChannels = mutableListOf<Mat>(); Core.split(ambient, ambientChannels)
    val denoised = ambientChannels.map { guidedFilter(guide, it, radius, 4e-4) }

    // Claude: flash detail is the flash photo divided by an edge-preserving blur of itself
    val flashBase = guidedFilter(guide, guide, radius, 1e-2)
    val flashDetail = Mat(); val num = Mat()
    Core.add(guide, Scalar.all(0.02), num); Core.add(flashBase, Scalar.all(0.02), flashDetail)
    Core.divide(num, flashDetail, flashDetail)

    // Claude: trust the detail only where the flash lit the scene without clipping
    val shadowOk = Mat(); Core.subtract(flashLum, Scalar.all(0.01), shadowOk); Core.multiply(shadowOk, Scalar.all(1 / 0.04), shadowOk)
    val glareOk = Mat(); Core.subtract(Mat(flashLum.size(), CvType.CV_32F, Scalar.all(0.95)), flashLum, glareOk); Core.multiply(glareOk, Scalar.all(1 / 0.05), glareOk)
    val trust = Mat(); Core.min(shadowOk, glareOk, trust)
    Core.max(trust, Scalar.all(0.0), trust); Core.min(trust, Scalar.all(1.0), trust)
    Imgproc.GaussianBlur(trust, trust, Size(0.0, 0.0), radius.toDouble())

    // detailUsed = 1 + strength * trust * (detail - 1)
    Core.subtract(flashDetail, Scalar.all(1.0), flashDetail)
    Core.multiply(flashDetail, trust, flashDetail, detail)
    Core.add(flashDetail, Scalar.all(1.0), flashDetail)
    for (c in denoised) Core.multiply(c, flashDetail, c)
    val fused = Mat(); Core.merge(denoised, fused)

    val out = fused.toGamma8()
    val result = previewOrSave(out, 0, "flashfusion", paths[0])
    listOf(ambient8, flash8, ambient, flash, flashLum, guide, flashBase, flashDetail, num, shadowOk, glareOk, trust, fused, out)
        .forEach { it.release() }
    (ambientChannels + denoised).forEach { it.release() }
    return result
}
