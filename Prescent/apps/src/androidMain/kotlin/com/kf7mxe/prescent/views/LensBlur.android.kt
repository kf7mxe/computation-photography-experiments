package com.kf7mxe.prescent.views

import org.opencv.core.*
import org.opencv.imgproc.Imgproc

/**
 * Returns the 8-bit RGB [sharp] photo with a synthetic lens blur that grows with distance from [focalDepth],
 * up to a disc of [strength] × 1/40 of the width at half the depth range away.
 *
 * [depth] (`CV_32F`, 0 = near, 1 = far) is trusted in proportion to [confidence] (`CV_32F`, 0 to 1); where it's
 * low (flat or unmatched areas) the depth of confident areas nearby is used instead. The map is then snapped to
 * the photo's edges, and blurring happens in linear light, so bright highlights bloom into discs like a real lens.
 */
internal fun portraitBlur(sharp: Mat, depth: Mat, confidence: Mat, focalDepth: Double, strength: Double): Mat {
    val w = sharp.cols()
    val weighted = Mat(); Core.multiply(depth, confidence, weighted)
    val spread = Size(0.0, 0.0); val wide = w / 20.0
    Imgproc.GaussianBlur(weighted, weighted, spread, wide); val conf = Mat(); Imgproc.GaussianBlur(confidence, conf, spread, wide)
    Core.add(conf, Scalar.all(1e-6), conf)
    val filled = Mat(); Core.divide(weighted, conf, filled)
    // filledDepth = confidence * depth + (1 - confidence) * filled
    val filledDepth = Mat(); Core.subtract(depth, filled, filledDepth)
    Core.multiply(filledDepth, confidence, filledDepth); Core.add(filledDepth, filled, filledDepth)

    val guide = Mat(); Imgproc.cvtColor(sharp, guide, Imgproc.COLOR_RGB2GRAY); guide.convertTo(guide, CvType.CV_32F, 1.0 / 255)
    val refined = guidedFilter(guide, filledDepth, maxOf(4, w / 100), 1e-3)

    // Claude: blur level per pixel, 0 (in focus) to 1 (half the depth range away or more)
    val level = Mat(); Core.subtract(refined, Scalar.all(focalDepth), level)
    Core.absdiff(level, Scalar.all(0.0), level)
    Core.multiply(level, Scalar.all(2.0), level); Core.min(level, Scalar.all(1.0), level)

    val linear = sharp.toLinear()
    val steps = 6
    val maxRadius = strength * w / 40
    val result = Mat.zeros(linear.size(), CvType.CV_32FC3)
    for (k in 0 until steps) {
        // tent weight of this blur step: max(0, 1 - |level·(steps-1) - k|)
        val weight = Mat(); Core.multiply(level, Scalar.all((steps - 1).toDouble()), weight)
        Core.subtract(weight, Scalar.all(k.toDouble()), weight); Core.absdiff(weight, Scalar.all(0.0), weight)
        Core.subtract(Mat(weight.size(), CvType.CV_32F, Scalar.all(1.0)), weight, weight); Core.max(weight, Scalar.all(0.0), weight)
        if (Core.countNonZero(weight) == 0) { weight.release(); continue }
        val radius = (maxRadius * k / (steps - 1)).toInt()
        val blurred = if (radius < 1) linear.clone() else {
            val disc = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(2.0 * radius + 1, 2.0 * radius + 1))
            val kernel = Mat(); disc.convertTo(kernel, CvType.CV_32F, 1.0 / Core.countNonZero(disc))
            Mat().also { Imgproc.filter2D(linear, it, -1, kernel, Point(-1.0, -1.0), 0.0, Core.BORDER_REFLECT); disc.release(); kernel.release() }
        }
        val weight3 = Mat(); Core.merge(listOf(weight, weight, weight), weight3)
        Core.multiply(blurred, weight3, blurred)
        Core.add(result, blurred, result)
        weight.release(); weight3.release(); blurred.release()
    }
    val out = result.toGamma8()
    listOf(weighted, conf, filled, filledDepth, guide, refined, level, linear, result).forEach { it.release() }
    return out
}
