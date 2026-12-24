package com.kf7mxe.prescent.views

import android.util.Log
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.log2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

// ═════════════════════════════════════════════════════════════════════════════
// Advanced HDR Algorithms  —  PhotonCamera-inspired pipeline
// ═════════════════════════════════════════════════════════════════════════════

private const val TAG = "HdrAlgorithms"

// ── 1. Hot Pixel Detection & Correction ────────────────────────────────────
// Detects isolated bright/dark pixels by comparing each pixel to its
// 3×3 neighbourhood median. A pixel is "hot" if its deviation exceeds
// a noise-adaptive threshold.

data class HotPixelDetector(
    val thresholdMultiplier: Double = 3.0
)

fun detectAndFixHotPixels(
    bgr: Mat,
    detector: HotPixelDetector = HotPixelDetector()
): Mat {
    val result = Mat()
    bgr.convertTo(result, CvType.CV_32F, 1.0 / 255.0)

    val channels = mutableListOf<Mat>()
    Core.split(result, channels)

    val fixed = channels.map { ch -> fixChannelHotPixels(ch, detector) }

    Core.merge(fixed, result)
    result.convertTo(result, CvType.CV_8UC3, 255.0)
    channels.forEach { it.release() }
    fixed.forEach { it.release() }
    return result
}

private fun fixChannelHotPixels(channel: Mat, detector: HotPixelDetector): Mat {
    val median = Mat()
    Imgproc.medianBlur(channel, median, 3)
    val diff = Mat()
    Core.absdiff(channel, median, diff)
    val noiseSigma = estimateNoiseSigma(channel)
    // Claude: an unusable noise model gives sigma 0, which would replace every pixel with its median
    if (noiseSigma < 1e-4) {
        median.release(); diff.release()
        return channel.clone()
    }
    val threshold = noiseSigma * detector.thresholdMultiplier
    val mask = Mat()
    Core.compare(diff, Scalar(threshold), mask, Core.CMP_GT)
    val result = Mat()
    channel.copyTo(result)
    median.copyTo(result, mask)
    median.release(); diff.release(); mask.release()
    return result
}

// ═════════════════════════════════════════════════════════════════════════════
// 11. Multi-Scale Guided Fusion
// ═════════════════════════════════════════════════════════════════════════════
// Edge-aware multi-scale blending using bilateral filter (guided filter proxy).
// Replaces Gaussian pyramid with bilateral filtering for edge-preserving
// decomposition — eliminates halos around high-contrast edges.
// ═════════════════════════════════════════════════════════════════════════════

data class GuidedFusionConfig(
    val levels: Int = 4,
    val sigmaColor: Double = 30.0,
    val sigmaSpace: Double = 30.0,
    val bilateralRadius: Int = 9
)

fun multiScaleGuidedFusion(
    mats: List<Mat>,
    cfg: GuidedFusionConfig = GuidedFusionConfig()
): Mat {
    if (mats.isEmpty()) return Mat()
    if (mats.size == 1) return mats[0].clone()
    Log.d(TAG, "Multi-Scale Guided Fusion: ${mats.size} frames, ${cfg.levels} levels")

    val weights = mats.map { wellExposedness(it) }
    // Claude: each level is edge-preserving smoothed before taking its detail, so noise is left out while edges stay
    val out = pyramidBlend(mats, weights, cfg.levels) { level ->
        Mat().also { Imgproc.bilateralFilter(level, it, cfg.bilateralRadius, cfg.sigmaColor / 255.0, cfg.sigmaSpace) }
    }
    weights.forEach { it.release() }
    return out
}

// ═════════════════════════════════════════════════════════════════════════════
// 12. Exposure Stack Joint Denoising
// ═════════════════════════════════════════════════════════════════════════════
// Uses the well-exposed bracket as a guide to denoise underexposed (noisy)
// bracket via joint bilateral filter. The underexposed frame is denoised
// where the guide has texture, producing a clean dark frame for HDR merging.
// ═════════════════════════════════════════════════════════════════════════════

data class JointDenoiseConfig(
    val bilateralRadius: Int = 5,
    val sigmaColor: Double = 40.0,
    val sigmaSpace: Double = 20.0
)

fun exposureStackJointDenoise(
    underExposed: Mat,
    wellExposed: Mat,
    cfg: JointDenoiseConfig = JointDenoiseConfig()
): Mat {
    Log.d(TAG, "Joint denoise: underexposed=${underExposed.size()}, well-exposed=${wellExposed.size()}")

    val underF = Mat(); underExposed.convertTo(underF, CvType.CV_32F, 1.0 / 255.0)
    val wellF = Mat(); wellExposed.convertTo(wellF, CvType.CV_32F, 1.0 / 255.0)

    // Ensure same size
    if (underF.size() != wellF.size()) {
        Imgproc.resize(wellF, wellF, underF.size())
    }

    val underLum = Mat(); Imgproc.cvtColor(underF, underLum, Imgproc.COLOR_RGB2GRAY)
    val wellLum = Mat(); Imgproc.cvtColor(wellF, wellLum, Imgproc.COLOR_RGB2GRAY)

    // Joint bilateral filter: use well-exposed luminance as guide
    // OpenCV's bilateralFilter doesn't support a separate guide image.
    // Approximation: run bilateral on underexposed with large sigmaColor,
    // then recompose using well-exposed edge map.
    val denoisedUnder = Mat()
    Imgproc.bilateralFilter(underLum, denoisedUnder, cfg.bilateralRadius, cfg.sigmaColor * 2 / 255.0, cfg.sigmaSpace)

    // Compute well-exposed edge mask (where well-exposed has texture)
    // Claude: gradient magnitude; a single Sobel(1, 1) is the cross derivative and misses straight edges
    val gx = Mat(); val gy = Mat()
    Imgproc.Sobel(wellLum, gx, CvType.CV_32F, 1, 0, 3)
    Imgproc.Sobel(wellLum, gy, CvType.CV_32F, 0, 1, 3)
    val wellEdges = Mat()
    Core.magnitude(gx, gy, wellEdges)
    gx.release(); gy.release()
    Core.normalize(wellEdges, wellEdges, 0.0, 1.0, Core.NORM_MINMAX)

    // Blend: where guide has edges, keep original underexposed detail
    // where guide is flat, use denoised version
    val ones = Mat.ones(underLum.size(), CvType.CV_32F)
    val mask = Mat()
    Core.compare(wellEdges, Scalar(0.05), mask, Core.CMP_GT)
    mask.convertTo(mask, CvType.CV_32F)
    val inverseMask = Mat()
    Core.subtract(ones, mask, inverseMask)
    val underDetail = Mat()
    Core.multiply(underLum, mask, underDetail)
    val denoisedDetail = Mat()
    Core.multiply(denoisedUnder, inverseMask, denoisedDetail)
    val blended = Mat()
    Core.add(underDetail, denoisedDetail, blended)

    val ratio = Mat()
    val origLum = Mat(); Imgproc.cvtColor(underF, origLum, Imgproc.COLOR_RGB2GRAY)
    Core.max(origLum, Scalar(1e-6), origLum)
    Core.divide(blended, origLum, ratio)
    val chs = mutableListOf<Mat>()
    Core.split(underF, chs)
    for (ch in chs) { Core.multiply(ch, ratio, ch) }
    val result = Mat()
    Core.merge(chs, result)
    ones.release(); inverseMask.release(); underDetail.release(); denoisedDetail.release()
    chs.forEach { it.release() }
    val out = Mat()
    result.convertTo(out, CvType.CV_8UC3, 255.0)

    underF.release(); wellF.release(); underLum.release(); wellLum.release()
    denoisedUnder.release(); wellEdges.release(); blended.release()
    mask.release(); ratio.release(); origLum.release()
    result.release()
    return out
}

fun jointDenoiseBracketPair(
    mats: List<Mat>,
    cfg: JointDenoiseConfig = JointDenoiseConfig()
): List<Mat> {
    if (mats.size < 2) return mats
    // Claude: the guide is the frame closest to mid-grey; the brightest is often blown out and has no edges there
    val brightness = mats.map { Core.mean(it).`val`.take(3).average() }
    val wellIdx = mats.indices.minBy { abs(brightness[it] - 118.0) }
    val results = mats.toMutableList()
    for (i in mats.indices) {
        // Claude: only darker frames are noisy enough to need it
        if (brightness[i] < brightness[wellIdx]) {
            results[i] = exposureStackJointDenoise(mats[i], mats[wellIdx], cfg)
        }
    }
    return results
}

// ═════════════════════════════════════════════════════════════════════════════
// 13. Dark Channel Prior Dehazing
// ═════════════════════════════════════════════════════════════════════════════
// Single-image dehazing using dark channel prior.
// Estimates atmospheric light and transmission map, then recovers haze-free
// image. Dramatically improves landscape/mountain photos.
// ═════════════════════════════════════════════════════════════════════════════

data class DehazeConfig(
    val patchSize: Int = 15,
    val omega: Double = 0.95,
    val t0: Double = 0.1,
    val refineRadius: Int = 30
)

fun darkChannelPriorDehaze(
    bgr: Mat,
    cfg: DehazeConfig = DehazeConfig()
): Mat {
    Log.d(TAG, "Dark channel prior dehazing")

    val floatMat = Mat()
    bgr.convertTo(floatMat, CvType.CV_32F, 1.0 / 255.0)

    // 1. Dark channel: min of R, G, B in local patch
    val channels = mutableListOf<Mat>()
    Core.split(floatMat, channels)
    val dark = Mat()
    Core.min(channels[0], channels[1], dark)
    Core.min(dark, channels[2], dark)
    val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(cfg.patchSize.toDouble(), cfg.patchSize.toDouble()))
    Imgproc.erode(dark, dark, kernel)

    // 2. Estimate atmospheric light: top 0.1% brightest dark channel pixels
    // Claude: percentile() works on a 256 px copy, avoiding a boxed sort of every pixel
    val airlightThreshold = percentile(dark, 0.999).toFloat()
    // Claude: mean of the threshold-selected pixels — same result as the old per-pixel JNI loop, one call
    val airlightMask = Mat()
    Core.compare(dark, Scalar(airlightThreshold.toDouble()), airlightMask, Core.CMP_GE)
    var airlight = doubleArrayOf(0.0, 0.0, 0.0)
    if (Core.countNonZero(airlightMask) > 0) {
        for (c in 0..2) airlight[c] = Core.mean(channels[c], airlightMask).`val`[0]
    } else {
        // Claude: no pixel above the threshold — use the image mean so the divide below stays finite
        for (c in 0..2) airlight[c] = Core.mean(channels[c]).`val`[0]
    }
    airlightMask.release()
    // Claude: a fully black image would still give zeros — keep the divisor non-zero
    for (c in 0..2) if (airlight[c] <= 0.0) airlight[c] = 1e-6

    // 3. Transmission map
    val normalized = Mat()
    Core.divide(floatMat, Scalar(airlight[0], airlight[1], airlight[2]), normalized)
    // Compute dark channel on the normalized image
    val normChannels = mutableListOf<Mat>()
    Core.split(normalized, normChannels)
    val trans = Mat()
    Core.min(normChannels[0], normChannels[1], trans)
    Core.min(trans, normChannels[2], trans)
    Imgproc.erode(trans, trans, kernel)
    Core.multiply(trans, Scalar(cfg.omega), trans)
    val ones = Mat.ones(trans.size(), CvType.CV_32F)
    Core.subtract(ones, trans, trans)
    ones.release()
    Core.max(trans, Scalar(cfg.t0), trans)

    // 4. Refine transmission with a guided filter, so it follows the image's edges without halos
    val gray = Mat(); Imgproc.cvtColor(floatMat, gray, Imgproc.COLOR_RGB2GRAY)
    val transRefined = guidedFilter(gray, trans, maxOf(cfg.refineRadius, bgr.cols() / 50), 1e-3)
    gray.release()
    Core.max(transRefined, Scalar(cfg.t0), transRefined)

    // 5. Recover dehazed image
    val result = Mat()
    val outChannels = mutableListOf<Mat>()
    for (c in 0 until 3) {
        val numerator = Mat()
        Core.subtract(channels[c], Scalar(airlight[c]), numerator)
        val denoised = Mat()
        Core.divide(numerator, transRefined, denoised)
        Core.add(denoised, Scalar(airlight[c]), denoised)
        Core.max(denoised, Scalar(0.0), denoised)
        Core.min(denoised, Scalar(1.0), denoised)
        outChannels.add(denoised)
    }
    Core.merge(outChannels, result)

    val out = Mat()
    result.convertTo(out, CvType.CV_8UC3, 255.0)

    floatMat.release(); dark.release(); kernel.release()
    channels.forEach { it.release() }; normChannels.forEach { it.release() }
    normalized.release(); trans.release(); transRefined.release()
    result.release(); outChannels.forEach { it.release() }
    return out
}

// ═════════════════════════════════════════════════════════════════════════════
// 14. Multi-Frame Super Resolution
// ═════════════════════════════════════════════════════════════════════════════
// Estimates sub-pixel shifts between frames via phase correlation, then
// fuses into a higher-resolution output using shift-and-add interpolation.
// ═════════════════════════════════════════════════════════════════════════════

data class SuperResConfig(
    val scaleFactor: Int = 2,
    val sharpening: Double = 0.3
)

fun multiFrameSuperResolution(
    mats: List<Mat>,
    cfg: SuperResConfig = SuperResConfig()
): Mat {
    Log.d(TAG, "Multi-frame super resolution: ${mats.size} frames, ${cfg.scaleFactor}x")

    if (mats.isEmpty()) return Mat()
    if (mats.size == 1) {
        val out = Mat()
        Imgproc.resize(mats[0], out, Size(), cfg.scaleFactor.toDouble(), cfg.scaleFactor.toDouble(), Imgproc.INTER_CUBIC)
        return out
    }

    val floatMats = mats.map { m ->
        val f = Mat(); m.convertTo(f, CvType.CV_32F, 1.0 / 255.0); f
    }
    val h = floatMats[0].rows()
    val w = floatMats[0].cols()

    val refGray = Mat(); Imgproc.cvtColor(floatMats[0], refGray, Imgproc.COLOR_RGB2GRAY)

    // Estimate sub-pixel shifts via ECC (translation only)
    val shifts = mutableListOf<Pair<Double, Double>>()
    shifts.add(0.0 to 0.0)
    for (i in 1 until floatMats.size) {
        val gray = Mat(); Imgproc.cvtColor(floatMats[i], gray, Imgproc.COLOR_RGB2GRAY)
        val warpMat = Mat.eye(2, 3, CvType.CV_32F)
        val criteria = TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 30, 1e-3)
        try {
            Video.findTransformECC(refGray, gray, warpMat, Video.MOTION_TRANSLATION, criteria)
            val data = FloatArray(6)
            warpMat.get(0, 0, data)
            shifts.add(data[2].toDouble() to data[5].toDouble())
        } catch (e: Exception) {
            Log.w(TAG, "ECC failed for frame $i, assuming zero shift", e)
            shifts.add(0.0 to 0.0)
        }
        gray.release(); warpMat.release()
    }

    // Build high-res grid via shift-and-add
    val outH = h * cfg.scaleFactor
    val outW = w * cfg.scaleFactor
    val accumulator = Mat.zeros(outH, outW, CvType.CV_32FC3)
    val weightMap = Mat.zeros(outH, outW, CvType.CV_32F)

    for ((frameIdx, floatMat) in floatMats.withIndex()) {
        val (shiftX, shiftY) = shifts[frameIdx]
        val sx = shiftX * cfg.scaleFactor
        val sy = shiftY * cfg.scaleFactor

        val channels = mutableListOf<Mat>()
        Core.split(floatMat, channels)
        for (ci in 0 until 3) {
            val ch = channels[ci]
            val upCh = Mat()
            Imgproc.resize(ch, upCh, Size(outW.toDouble(), outH.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            val shifted = Mat()
            val translation = org.opencv.core.Mat(2, 3, CvType.CV_64F).apply {
                put(0, 0, 1.0, 0.0, sx)
                put(1, 0, 0.0, 1.0, sy)
            }
            Imgproc.warpAffine(upCh, shifted, translation, Size(outW.toDouble(), outH.toDouble()), Imgproc.INTER_LINEAR + Imgproc.WARP_INVERSE_MAP, Core.BORDER_REFLECT)
            val weight = Mat(outH, outW, CvType.CV_32F, Scalar(1.0))
            val weightedCh = Mat()
            Core.multiply(shifted, weight, weightedCh)
            val accCh = Mat()
            Core.extractChannel(accumulator, accCh, ci)
            Core.add(accCh, weightedCh, accCh)
            Core.insertChannel(accCh, accumulator, ci)
            Core.add(weightMap, weight, weightMap)
            shifted.release(); translation.release(); weight.release(); weightedCh.release(); accCh.release()
            upCh.release()
        }
        channels.forEach { it.release() }
    }

    // Normalize: expand weightMap to 3-channel to match the 3-channel accumulator
    val result = Mat()
    val weightMap3ch = Mat()
    val wChans = listOf(weightMap, weightMap, weightMap)
    Core.merge(wChans, weightMap3ch)
    Core.divide(accumulator, weightMap3ch, result)
    weightMap3ch.release()
    Core.max(result, Scalar.all(0.0), result)
    Core.min(result, Scalar.all(1.0), result)

    // Light unsharp mask sharpening
    if (cfg.sharpening > 0.01) {
        val lum = Mat(); Imgproc.cvtColor(result, lum, Imgproc.COLOR_RGB2GRAY)
        val blurred = Mat(); Imgproc.GaussianBlur(lum, blurred, Size(3.0, 3.0), 0.0)
        val detail = Mat(); Core.subtract(lum, blurred, detail)
        val amount = cfg.sharpening * 0.5
        val enhanced = Mat(); Core.addWeighted(lum, 1.0, detail, amount, 0.0, enhanced)
        Core.max(lum, Scalar(1e-6), lum)
        val ratio = Mat(); Core.divide(enhanced, lum, ratio)
        val chans = mutableListOf<Mat>(); Core.split(result, chans)
        for (ch in chans) { Core.multiply(ch, ratio, ch) }
        Core.merge(chans, result)  // merge back into result (no unused "sharpened" Mat)
        lum.release(); blurred.release(); detail.release(); enhanced.release()
        ratio.release(); chans.forEach { it.release() }
    }

    val out = Mat()
    result.convertTo(out, CvType.CV_8UC3, 255.0)

    floatMats.forEach { it.release() }; refGray.release()
    accumulator.release(); weightMap.release(); result.release()
    return out
}

// ═════════════════════════════════════════════════════════════════════════════
// 15. Retinex Tone Mapping
// ═════════════════════════════════════════════════════════════════════════════
// Decomposes image into illumination × reflectance. Compresses illumination
// (large-scale lighting) while preserving reflectance (detail/texture).
// Produces very natural, artifact-free results.
// ═════════════════════════════════════════════════════════════════════════════

data class RetinexConfig(
    val gaussianSigma: Double = 30.0,
    val compression: Double = 0.5,
    val gamma: Double = 0.8
)

fun retinexToneMap(
    mats: List<Mat>,
    cfg: RetinexConfig = RetinexConfig()
): Mat {
    Log.d(TAG, "Retinex tone mapping: ${mats.size} frames")

    // Merge via simple average for Retinex decomposition
    val merged = Mat.zeros(mats[0].size(), CvType.CV_32FC3)
    for (m in mats) Imgproc.accumulate(m, merged)
    Core.multiply(merged, Scalar.all(1.0 / (255.0 * mats.size)), merged)

    // Claude: working on luminance alone keeps hues; per-channel Retinex shifts them
    val lum = Mat()
    Imgproc.cvtColor(merged, lum, Imgproc.COLOR_RGB2GRAY)
    Core.max(lum, Scalar(1e-6), lum)

    // Illumination = Gaussian blur (large-scale lighting)
    val illumination = Mat()
    val sigma = cfg.gaussianSigma * lum.previewShrink()
    val kSize = ((sigma * 2.0).roundToInt() or 1).coerceAtLeast(3)
    Imgproc.GaussianBlur(lum, illumination, Size(kSize.toDouble(), kSize.toDouble()), sigma)

    // Reflectance = input / illumination
    val reflectance = Mat()
    Core.divide(lum, illumination, reflectance)

    // Claude: a power curve compresses large-scale lighting; a plain scale cancels against the reflectance division
    val newLum = Mat()
    Core.pow(illumination, cfg.compression, newLum)
    Core.multiply(newLum, reflectance, newLum)
    Core.min(newLum, Scalar(1.0), newLum)
    Core.pow(newLum, cfg.gamma, newLum)

    val result = Mat()
    recolor(merged, lum, newLum, 1.0, result)

    val out = Mat()
    result.convertTo(out, CvType.CV_8UC3, 255.0)

    lum.release(); illumination.release(); reflectance.release(); newLum.release()
    merged.release()
    result.release()
    return out
}

// ═════════════════════════════════════════════════════════════════════════════
// 16. Saliency-Weighted Exposure Fusion
// ═════════════════════════════════════════════════════════════════════════════
// Computes per-pixel saliency (frequency-tuned), uses it as a weight in
// Mertens-style fusion. Keeps sky well-exposed while preserving detail in
// attention-grabbing foreground objects.
// ═════════════════════════════════════════════════════════════════════════════

data class SaliencyFusionConfig(
    val saliencyWeight: Double = 0.4,
    val contrastWeight: Double = 1.0,
    val saturationWeight: Double = 1.0,
    val exposureWeight: Double = 0.0
)

fun saliencyWeightedFusion(
    mats: List<Mat>,
    cfg: SaliencyFusionConfig = SaliencyFusionConfig()
): Mat {
    Log.d(TAG, "Saliency-weighted fusion: ${mats.size} frames")

    // Claude: each frame is converted to float only while its weights are built, so all frames are never held as float
    val weightMaps = mats.map { m ->
        val fm = Mat(); m.convertTo(fm, CvType.CV_32F, 1.0 / 255.0)
        val gray = Mat(); Imgproc.cvtColor(fm, gray, Imgproc.COLOR_RGB2GRAY)

        // Frequency-tuned saliency
        val blurred = Mat()
        val kSize = ((fm.rows() * 0.05).roundToInt() or 1).coerceIn(3, 101)
        Imgproc.GaussianBlur(gray, blurred, Size(kSize.toDouble(), kSize.toDouble()), 0.0)
        val saliency = Mat()
        Core.absdiff(gray, blurred, saliency)
        Core.normalize(saliency, saliency, 0.0, 1.0, Core.NORM_MINMAX)
        blurred.release()

        // Mertens weights
        val contrast = Mat()
        val lap = Mat(); Imgproc.Laplacian(gray, lap, CvType.CV_32F)
        Core.absdiff(lap, Scalar.all(0.0), contrast)

        val sat = Mat()
        val chans = mutableListOf<Mat>(); Core.split(fm, chans)
        val mean = Mat(); Core.add(chans[0], chans[1], mean); Core.add(mean, chans[2], mean)
        Core.multiply(mean, Scalar(1.0 / 3.0), mean)
        var first = true
        val satSq = Mat()
        for (c in chans) {
            val diff = Mat(); Core.subtract(c, mean, diff)
            val sq = Mat(); Core.multiply(diff, diff, sq)
            if (first) { sq.copyTo(satSq); first = false } else Core.add(satSq, sq, satSq)
            diff.release(); sq.release()
        }
        Core.multiply(satSq, Scalar(1.0 / 3.0), satSq)
        Core.sqrt(satSq, sat)

        val exp = Mat()
        Core.subtract(fm, Scalar(0.5, 0.5, 0.5), exp)
        Core.multiply(exp, exp, exp)
        val expGray = Mat(); Imgproc.cvtColor(exp, expGray, Imgproc.COLOR_RGB2GRAY)
        Core.multiply(expGray, Scalar(-1.0), expGray)
        Core.exp(expGray, expGray)

        // Combine weights
        val weight = Mat()
        Core.addWeighted(contrast, cfg.contrastWeight, sat, cfg.saturationWeight, 0.0, weight)
        Core.addWeighted(weight, 1.0, expGray, cfg.exposureWeight, 0.0, weight)
        Core.add(weight, Scalar(1e-6), weight)

        // Saliency boost
        val boosted = Mat()
        Core.addWeighted(weight, 1.0 - cfg.saliencyWeight, saliency, cfg.saliencyWeight, 0.0, boosted)
        Core.max(boosted, Scalar(1e-6), boosted)

        fm.release(); gray.release(); saliency.release(); lap.release(); contrast.release()
        chans.forEach { it.release() }; mean.release(); satSq.release()
        sat.release(); exp.release(); expGray.release(); weight.release()
        boosted
    }

    // Claude: blending through a pyramid keeps the noisy per-pixel weights from showing as blotches and seams
    val out = pyramidBlend(mats, weightMaps, levels = 8)
    weightMaps.forEach { it.release() }
    return out
}

// ═════════════════════════════════════════════════════════════════════════════
// 17. Artistic Effects: Orton, Miniature/Tilt-Shift, Bokeh
// ═════════════════════════════════════════════════════════════════════════════
// Creative filters applied to the final tonemapped result.
// ═════════════════════════════════════════════════════════════════════════════

enum class ArtisticEffect(val label: String) {
    ORTON("Orton Effect"),
    MINIATURE("Miniature/Tilt-Shift"),
    BOKEH("Bokeh Blur")
}

data class ArtisticConfig(
    val effect: ArtisticEffect = ArtisticEffect.ORTON,
    val ortonBlurRadius: Int = 15,
    val ortonOpacity: Double = 0.4,
    val miniatureFocusY: Double = 0.5,
    val miniatureBlurHeight: Double = 0.3,
    val bokehRadius: Int = 25
)

fun applyArtisticEffect(
    bgr: Mat,
    config: ArtisticConfig = ArtisticConfig()
): Mat {
    return when (config.effect) {
        ArtisticEffect.ORTON -> ortonEffect(bgr, config)
        ArtisticEffect.MINIATURE -> miniatureEffect(bgr, config)
        ArtisticEffect.BOKEH -> bokehEffect(bgr, config)
    }
}

/** Pixel radii from the UI are defined at 1024 px; scale them so previews and full-size results look alike. */
private fun Mat.sizeScale(): Double = max(rows(), cols()) / 1024.0

/**
 * Returns how much smaller this image is than the 1024 px preview that pixel-sized settings were tuned on, at most
 * `1`, so thumbnails look like the preview while full-size images keep today's (and today's speed of) filters.
 */
internal fun Mat.previewShrink(): Double = minOf(1.0, max(rows(), cols()) / 1024.0)

private fun oddKernel(sigma: Double): Double = ((sigma * 6).toInt() or 1).coerceAtLeast(3).toDouble()

private fun smoothstep(edge0: Double, edge1: Double, x: Double): Double {
    val t = ((x - edge0) / (edge1 - edge0)).coerceIn(0.0, 1.0)
    return t * t * (3 - 2 * t)
}

/** Returns `base * (1 - mask) + overlay * mask` for float images; [mask] is single channel. */
private fun blendByMask(base: Mat, overlay: Mat, mask: Mat): Mat {
    val mask3 = Mat(); Core.merge(listOf(mask, mask, mask), mask3)
    val inverse = Mat(); Core.multiply(mask3, Scalar.all(-1.0), inverse); Core.add(inverse, Scalar.all(1.0), inverse)
    val a = Mat(); Core.multiply(base, inverse, a)
    val b = Mat(); Core.multiply(overlay, mask3, b)
    Core.add(a, b, a)
    mask3.release(); inverse.release(); b.release()
    return a
}

/** Dreamy glow: a screen-brightened, blurred copy blended over the original. */
private fun ortonEffect(rgb: Mat, config: ArtisticConfig): Mat {
    Log.d(TAG, "Orton effect")

    val floatMat = Mat(); rgb.convertTo(floatMat, CvType.CV_32F, 1.0 / 255.0)

    // Screen with itself: 1 - (1 - x)^2
    val bright = Mat()
    Core.multiply(floatMat, Scalar.all(-1.0), bright); Core.add(bright, Scalar.all(1.0), bright)
    Core.multiply(bright, bright, bright)
    Core.multiply(bright, Scalar.all(-1.0), bright); Core.add(bright, Scalar.all(1.0), bright)

    val sigma = config.ortonBlurRadius * 0.5 * floatMat.sizeScale()
    val k = oddKernel(sigma)
    Imgproc.GaussianBlur(bright, bright, Size(k, k), sigma)

    val result = Mat()
    Core.addWeighted(floatMat, 1.0 - config.ortonOpacity, bright, config.ortonOpacity, 0.0, result)

    val out = Mat()
    result.convertTo(out, CvType.CV_8UC3, 255.0)

    floatMat.release(); bright.release(); result.release()
    return out
}

/** Tilt-shift look: everything outside a horizontal focus band is blurred, with a smooth transition. */
private fun miniatureEffect(rgb: Mat, config: ArtisticConfig): Mat {
    Log.d(TAG, "Miniature/tilt-shift effect")

    val floatMat = Mat(); rgb.convertTo(floatMat, CvType.CV_32F, 1.0 / 255.0)
    val h = floatMat.rows(); val w = floatMat.cols()

    val sigma = config.bokehRadius * 0.4 * floatMat.sizeScale()
    val k = oddKernel(sigma)
    val blurred = Mat()
    Imgproc.GaussianBlur(floatMat, blurred, Size(k, k), sigma)

    // Per-row blend weight: 0 inside the sharp band, rising smoothly to 1 outside it
    val focusCenter = config.miniatureFocusY * h
    val blurHeight = config.miniatureBlurHeight * h
    val column = FloatArray(h) { y ->
        smoothstep(blurHeight * 0.3, blurHeight, abs(y - focusCenter)).toFloat()
    }
    val columnMat = Mat(h, 1, CvType.CV_32F); columnMat.put(0, 0, column)
    val mask = Mat(); Core.repeat(columnMat, 1, w, mask)

    val result = blendByMask(floatMat, blurred, mask)
    // Miniatures read better with a little extra saturation/contrast
    result.convertTo(result, -1, 1.1, -0.03)

    val out = Mat()
    result.convertTo(out, CvType.CV_8UC3, 255.0)

    floatMat.release(); blurred.release(); columnMat.release(); mask.release(); result.release()
    return out
}

/** Portrait-style background blur: a disc-shaped (not Gaussian) blur outside a centred elliptical focus area. */
private fun bokehEffect(rgb: Mat, config: ArtisticConfig): Mat {
    Log.d(TAG, "Bokeh blur effect")

    val floatMat = Mat(); rgb.convertTo(floatMat, CvType.CV_32F, 1.0 / 255.0)
    val h = floatMat.rows(); val w = floatMat.cols()

    val radius = (config.bokehRadius * 0.5 * floatMat.sizeScale()).coerceIn(1.0, 50.0)
    val diameter = (radius * 2).toInt() or 1
    val disc = Mat(); Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(diameter.toDouble(), diameter.toDouble())).convertTo(disc, CvType.CV_32F)
    Core.multiply(disc, Scalar.all(1.0 / Core.sumElems(disc).`val`[0]), disc)
    val blurred = Mat()
    Imgproc.filter2D(floatMat, blurred, -1, disc, Point(-1.0, -1.0), 0.0, Core.BORDER_REFLECT)

    // Focus area: sharp inside an ellipse covering the middle of the frame, fully blurred beyond 1.3× its edge
    val mask = Mat(h, w, CvType.CV_32F)
    val rowData = FloatArray(w)
    for (y in 0 until h) {
        val dy = (y - h / 2.0) / (0.35 * h)
        for (x in 0 until w) {
            val dx = (x - w / 2.0) / (0.35 * w)
            rowData[x] = smoothstep(0.8, 1.3, sqrt(dx * dx + dy * dy)).toFloat()
        }
        mask.put(y, 0, rowData)
    }

    val result = blendByMask(floatMat, blurred, mask)
    val out = Mat()
    result.convertTo(out, CvType.CV_8UC3, 255.0)

    floatMat.release(); disc.release(); blurred.release(); mask.release(); result.release()
    return out
}

/** Returns [rgb] enlarged by [scale] with Lanczos resampling and a light unsharp mask. */
fun upscaleImage(rgb: Mat, scale: Int): Mat {
    val out = Mat()
    Imgproc.resize(rgb, out, Size(), scale.toDouble(), scale.toDouble(), Imgproc.INTER_LANCZOS4)
    val blurred = Mat()
    Imgproc.GaussianBlur(out, blurred, Size(0.0, 0.0), 1.0)
    Core.addWeighted(out, 1.3, blurred, -0.3, 0.0, out)
    blurred.release()
    return out
}

/**
 * Returns copies of [mats] in which pixels that moved relative to the middle (reference) frame are replaced
 * by the reference scene re-exposed to match each frame, so merging cannot produce ghosts.
 *
 * Higher [strength] flags smaller differences as motion. Clipped pixels are ignored because they differ
 * through saturation, not motion.
 */
fun deghostFrames(mats: List<Mat>, strength: Float): List<Mat> {
    val refIdx = mats.size / 2
    fun grayFloat(mat: Mat): Mat {
        val gray = Mat(); Imgproc.cvtColor(mat, gray, Imgproc.COLOR_RGB2GRAY)
        gray.convertTo(gray, CvType.CV_32F, 1.0 / 255.0)
        return gray
    }
    val refGray = grayFloat(mats[refIdx])
    val refMedian = percentile(refGray, 0.5).coerceAtLeast(1e-3)
    val refFloat = Mat(); mats[refIdx].convertTo(refFloat, CvType.CV_32FC3, 1.0 / 255.0)
    val threshold = (0.25 - 0.2 * strength).coerceAtLeast(0.04)

    val result = mats.mapIndexed { i, mat ->
        if (i == refIdx) return@mapIndexed mat.clone()

        val gray = grayFloat(mat)
        val gain = refMedian / percentile(gray, 0.5).coerceAtLeast(1e-3)
        Core.multiply(gray, Scalar.all(gain), gray)

        val diff = Mat(); Core.absdiff(gray, refGray, diff)
        val moved = Mat(); Core.compare(diff, Scalar.all(threshold), moved, Core.CMP_GT)
        val refOk = Mat(); Core.inRange(refGray, Scalar.all(0.04), Scalar.all(0.96), refOk)
        val thisOk = Mat(); Core.inRange(gray, Scalar.all(0.04), Scalar.all(0.96), thisOk)
        Core.bitwise_and(moved, refOk, moved); Core.bitwise_and(moved, thisOk, moved)

        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(9.0, 9.0))
        Imgproc.dilate(moved, moved, kernel)
        val soft = Mat(); moved.convertTo(soft, CvType.CV_32F, 1.0 / 255.0)
        Imgproc.GaussianBlur(soft, soft, Size(15.0, 15.0), 0.0)

        // The reference, darkened/brightened to look like this exposure
        val frameFloat = Mat(); mat.convertTo(frameFloat, CvType.CV_32FC3, 1.0 / 255.0)
        val synthetic = Mat(); Core.multiply(refFloat, Scalar.all(1.0 / gain), synthetic)
        Core.min(synthetic, Scalar.all(1.0), synthetic)
        val blended = blendByMask(frameFloat, synthetic, soft)
        val out = Mat(); blended.convertTo(out, CvType.CV_8UC3, 255.0)

        gray.release(); diff.release(); moved.release(); refOk.release(); thisOk.release()
        kernel.release(); soft.release(); frameFloat.release(); synthetic.release(); blended.release()
        out
    }
    refGray.release(); refFloat.release()
    return result
}


// ── 2. Adaptive Noise Model ────────────────────────────────────────────────
// Estimates per-frame noise by analysing the variance vs brightness
// relationship (photon shot noise + read noise).
// Model: variance = noiseS * brightness + noiseO

data class NoiseModel(
    val noiseS: Double = 0.0,  // shot noise slope
    val noiseO: Double = 0.0   // read noise offset
)

fun estimateNoiseModel(image: Mat): NoiseModel {
    val gray = Mat()
    if (image.channels() > 1) {
        Imgproc.cvtColor(image, gray, Imgproc.COLOR_RGB2GRAY)
    } else {
        image.copyTo(gray)
    }

    val h = gray.rows(); val w = gray.cols()
    if (h < 10 || w < 10) {
        gray.release()
        return NoiseModel()
    }

    val numBins = 64
    val brightnessBins = IntArray(numBins) { 0 }
    val varianceBins = DoubleArray(numBins) { 0.0 }

    // Claude: per 8×8 tile mean and variance, all in one pass: INTER_AREA at an exact factor is a box average
    val tileSize = 8
    val tilesX = w / tileSize; val tilesY = h / tileSize
    val tiles = Size(tilesX.toDouble(), tilesY.toDouble())
    val x = Mat(); Mat(gray, Rect(0, 0, tilesX * tileSize, tilesY * tileSize)).convertTo(x, CvType.CV_32F)
    val x2 = Mat(); Core.multiply(x, x, x2)
    val mean = Mat(); Imgproc.resize(x, mean, tiles, 0.0, 0.0, Imgproc.INTER_AREA)
    val meanSq = Mat(); Imgproc.resize(x2, meanSq, tiles, 0.0, 0.0, Imgproc.INTER_AREA)
    val means = FloatArray(tilesX * tilesY); mean.get(0, 0, means)
    val meanSqs = FloatArray(tilesX * tilesY); meanSq.get(0, 0, meanSqs)
    x.release(); x2.release(); mean.release(); meanSq.release()
    val n = tileSize * tileSize
    for (i in means.indices) {
        val brightness = means[i].toDouble()
        val bin = (brightness * (numBins - 1)).toInt().coerceIn(0, numBins - 1)
        brightnessBins[bin]++
        varianceBins[bin] += max(0.0, meanSqs[i] - brightness * brightness) * n / (n - 1)
    }

    var sumW = 0.0; var sumWb = 0.0; var sumWv = 0.0
    var sumWb2 = 0.0; var sumWbv = 0.0
    var points = 0

    for (i in 0 until numBins) {
        val count = brightnessBins[i]
        if (count < 5) continue
        val brightness = (i.toDouble() + 0.5) / numBins
        val variance = varianceBins[i] / count
        val w = count.toDouble()
        sumW += w; sumWb += w * brightness; sumWv += w * variance
        sumWb2 += w * brightness * brightness; sumWbv += w * brightness * variance
        points++
    }

    gray.release()
    if (points < 3) return NoiseModel()

    val denom = sumW * sumWb2 - sumWb * sumWb
    if (denom < 1e-20) return NoiseModel()

    val noiseS = (sumW * sumWbv - sumWb * sumWv) / denom
    val noiseO = (sumWv - noiseS * sumWb) / sumW
    return NoiseModel(max(noiseS, 1e-10), max(noiseO, 1e-10))
}

private fun estimateNoiseSigma(image: Mat): Double {
    val model = estimateNoiseModel(image)
    val midBrightness = 0.5
    return sqrt(model.noiseS * midBrightness + model.noiseO)
}

// ── 3. Noise-aware Laplacian Pyramid Fusion ─────────────────────────────
// Exposure fusion through Laplacian pyramids that, beyond favouring well-exposed
// pixels, prefers longer exposures: they hold more light, so their shadows are cleaner.

data class PyramidMergeConfig(
    val levels: Int = 8,
    /** How strongly longer (cleaner) exposures are preferred; `0` weighs frames by exposedness only. */
    val noiseStrength: Double = 1.0
)

/** Returns the fusion of [mats] as 8-bit RGB; [exposures] are their relative exposures, in the same order. */
fun laplacianPyramidFusion(
    mats: List<Mat>,
    exposures: List<Double>,
    config: PyramidMergeConfig = PyramidMergeConfig()
): Mat {
    if (mats.isEmpty()) return Mat()
    if (mats.size == 1) return mats[0].clone()
    Log.d(TAG, "Laplacian pyramid fusion: ${mats.size} frames, noiseStrength=${config.noiseStrength}")

    val longest = exposures.max()
    val weights = mats.mapIndexed { i, m ->
        // Claude: shot-noise SNR grows with the square root of the light gathered
        wellExposedness(m).also { Core.multiply(it, Scalar(Math.pow(exposures[i] / longest, config.noiseStrength / 2)), it) }
    }
    val out = pyramidBlend(mats, weights, config.levels)
    weights.forEach { it.release() }
    return out
}

/** Returns per-pixel weights (CV_32F) peaking where the 8-bit RGB [rgb] is mid-grey, as in Mertens fusion. */
private fun wellExposedness(rgb: Mat): Mat {
    val gray = Mat()
    Imgproc.cvtColor(rgb, gray, Imgproc.COLOR_RGB2GRAY)
    val w = Mat()
    gray.convertTo(w, CvType.CV_32F, 1.0 / 255.0)
    gray.release()
    Core.subtract(w, Scalar(0.5), w)
    Core.multiply(w, w, w, -1.0 / (2 * 0.2 * 0.2))
    Core.exp(w, w)
    return w
}

/**
 * Returns 8-bit RGB [images] blended by per-pixel [weights] (CV_32F, any scale) as 8-bit RGB.
 *
 * Blending happens per Laplacian pyramid level, with the weights smoothed to match, so sharp weight changes
 * don't show as seams. [smooth], when given, filters each level before its detail is taken.
 */
private fun pyramidBlend(images: List<Mat>, weights: List<Mat>, levels: Int, smooth: ((Mat) -> Mat)? = null): Mat {
    val minSide = min(images[0].rows(), images[0].cols())
    val depth = levels.coerceIn(1, max(1, (ln(minSide / 8.0) / ln(2.0)).toInt()))
    val sum = Mat.zeros(weights[0].size(), CvType.CV_32F)
    for (w in weights) Core.add(sum, w, sum)
    Core.add(sum, Scalar(1e-12), sum)

    var blended: List<Mat>? = null
    for ((img, weight) in images.zip(weights)) {
        val w = Mat(); Core.divide(weight, sum, w)
        // Claude: only this frame is float at a time, and its weights stay single channel
        val gauss = mutableListOf(Mat().also { img.convertTo(it, CvType.CV_32F, 1.0 / 255.0) })
        val wGauss = mutableListOf(w)
        for (i in 1..depth) {
            gauss.add(Mat().also { Imgproc.pyrDown(gauss[i - 1], it) })
            wGauss.add(Mat().also { Imgproc.pyrDown(wGauss[i - 1], it) })
        }
        // Claude: detail levels plus the coarsest Gaussian level as the base
        val levelsOut = (0 until depth).map { i ->
            val up = Mat(); Imgproc.pyrUp(gauss[i + 1], up, gauss[i].size())
            val src = smooth?.invoke(gauss[i]) ?: gauss[i]
            val lap = Mat(); Core.subtract(src, up, lap)
            if (src !== gauss[i]) src.release()
            up.release()
            lap
        } + gauss[depth].clone()
        gauss.forEach { it.release() }
        for (i in levelsOut.indices) {
            val w3 = Mat(); Imgproc.cvtColor(wGauss[i], w3, Imgproc.COLOR_GRAY2RGB)
            Core.multiply(levelsOut[i], w3, levelsOut[i])
            w3.release()
        }
        wGauss.forEach { it.release() }
        blended = blended?.also { acc -> for (i in acc.indices) { Core.add(acc[i], levelsOut[i], acc[i]); levelsOut[i].release() } }
            ?: levelsOut
    }
    sum.release()

    val pyr = blended!!
    var recon = pyr[depth]
    for (i in depth - 1 downTo 0) {
        val up = Mat(); Imgproc.pyrUp(recon, up, pyr[i].size())
        Core.add(up, pyr[i], up)
        recon.release(); pyr[i].release()
        recon = up
    }
    val out = Mat()
    recon.convertTo(out, CvType.CV_8UC3, 255.0)
    recon.release()
    return out
}

private data class Pyramid(val gauss: List<Mat>, val laplace: List<Mat>)

private fun buildLaplacianPyramid(image: Mat, levels: Int): Pyramid {
    val gauss = mutableListOf<Mat>()
    val laplace = mutableListOf<Mat>()

    gauss.add(image.clone())
    for (i in 1..levels) {
        val down = Mat()
        Imgproc.pyrDown(gauss[i - 1], down)
        gauss.add(down)
    }

    for (i in 0 until levels) {
        val up = Mat()
        Imgproc.pyrUp(gauss[i + 1], up, gauss[i].size())
        val lap = Mat()
        Core.subtract(gauss[i], up, lap)
        laplace.add(lap)
        up.release()
    }

    return Pyramid(gauss, laplace)
}

// ── 4. Chromatic Aberration Correction ────────────────────────────────────
// Corrects lateral chromatic aberration by estimating scaling between
// R and B channels vs G, then applying inverse warp.

data class CACorrectionConfig(
    val strength: Double = 1.0
)

fun correctChromaticAberration(
    rgb: Mat,
    config: CACorrectionConfig = CACorrectionConfig()
): Mat {
    val h = rgb.rows(); val w = rgb.cols()
    val cx = w / 2.0; val cy = h / 2.0
    val maxR = sqrt(cx * cx + cy * cy)

    val channels = mutableListOf<Mat>()
    Core.split(rgb, channels)

    /** Returns [channel] magnified about the centre by [edgeScale] at the corners, fading to none at the centre. */
    fun rescaleRadially(channel: Mat, edgeScale: Double) = remapSmoothly(channel, Core.BORDER_REPLICATE) { x, y, out ->
        val dx = x - cx; val dy = y - cy
        val scale = 1.0 + (edgeScale - 1.0) * sqrt(dx * dx + dy * dy) / maxR
        out[0] = cx + dx / scale; out[1] = cy + dy / scale
    }
    val rCorrected = rescaleRadially(channels[0], 1.0 - 0.005 * config.strength)
    val bCorrected = rescaleRadially(channels[2], 1.0 + 0.005 * config.strength)

    val result = Mat()
    Core.merge(listOf(rCorrected, channels[1], bCorrected), result)
    channels.forEach { it.release() }
    rCorrected.release(); bCorrected.release()
    return result
}

/**
 * Returns [src] remapped so each output pixel (x, y) samples [src] at the point [sourceOf] writes into its `out`.
 *
 * [sourceOf] is only evaluated on a grid 8× coarser than [src] and interpolated in between, which is exact for
 * smooth distortions and keeps the tables off the Java heap.
 */
private fun remapSmoothly(src: Mat, border: Int, sourceOf: (x: Double, y: Double, out: DoubleArray) -> Unit): Mat {
    val h = src.rows(); val w = src.cols()
    val cw = max(2, w / 8); val ch = max(2, h / 8)
    val xs = FloatArray(cw * ch); val ys = FloatArray(cw * ch)
    val out = DoubleArray(2)
    for (j in 0 until ch) for (i in 0 until cw) {
        // Claude: the full-size pixel a coarse cell centre lands on under resize's pixel-centre convention
        sourceOf((i + 0.5) * w / cw - 0.5, (j + 0.5) * h / ch - 0.5, out)
        xs[j * cw + i] = out[0].toFloat(); ys[j * cw + i] = out[1].toFloat()
    }
    val coarseX = Mat(ch, cw, CvType.CV_32F); coarseX.put(0, 0, xs)
    val coarseY = Mat(ch, cw, CvType.CV_32F); coarseY.put(0, 0, ys)
    val mapX = Mat(); Imgproc.resize(coarseX, mapX, src.size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
    val mapY = Mat(); Imgproc.resize(coarseY, mapY, src.size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
    coarseX.release(); coarseY.release()
    val result = Mat()
    Imgproc.remap(src, result, mapX, mapY, Imgproc.INTER_LINEAR, border)
    mapX.release(); mapY.release()
    return result
}

// ── 5. Bayer Bilateral Denoising (on RGB luminance) ──────────────────────
// Edge-preserving denoising using OpenCV's bilateralFilter on luminance,
// then recombining with original color.

fun bilateralDenoise(
    bgr: Mat,
    filterRadius: Int = 5,
    sigmaColor: Double = 30.0,
    sigmaSpace: Double = 30.0
): Mat {
    val floatMat = Mat()
    bgr.convertTo(floatMat, CvType.CV_32F, 1.0 / 255.0)

    val lum = Mat()
    Imgproc.cvtColor(floatMat, lum, Imgproc.COLOR_RGB2GRAY)

    val denoised = Mat()
    Imgproc.bilateralFilter(lum, denoised, filterRadius, sigmaColor / 255.0, sigmaSpace)

    val ratio = Mat()
    Core.max(lum, Scalar(1e-6), lum)
    Core.divide(denoised, lum, ratio)

    val result = Mat()
    val channels = mutableListOf<Mat>()
    Core.split(floatMat, channels)
    for (ch in channels) {
        Core.multiply(ch, ratio, ch)
    }
    Core.merge(channels, result)

    result.convertTo(result, CvType.CV_8UC3, 255.0)

    floatMat.release(); lum.release(); denoised.release()
    ratio.release(); channels.forEach { it.release() }

    return result
}

// ── 6. Contrast Limited Sharpening ───────────────────────────────────────
// CLAHE-based sharpening: extracts high-freq detail, limits contrast,
// blends back. Like PhotonCamera's ContrastLimitedSharpening.

data class SharpeningConfig(
    val amount: Double = 0.5,
    val radius: Double = 1.0,
    val threshold: Double = 0.02  // don't sharpen below this contrast
)

fun contrastLimitedSharpening(
    bgr: Mat,
    config: SharpeningConfig = SharpeningConfig()
): Mat {
    val floatMat = Mat()
    bgr.convertTo(floatMat, CvType.CV_32F, 1.0 / 255.0)

    val lum = Mat()
    Imgproc.cvtColor(floatMat, lum, Imgproc.COLOR_RGB2GRAY)

    val kSize = ((config.radius * 30.0 + 3.0).toInt() or 1).coerceIn(3, 51)
    val blurred = Mat()
    Imgproc.GaussianBlur(lum, blurred, Size(kSize.toDouble(), kSize.toDouble()), 0.0)

    val detail = Mat()
    Core.subtract(lum, blurred, detail)

    val absDetail = Mat()
    Core.absdiff(detail, Scalar.all(0.0), absDetail)
    val mask = Mat()
    Core.compare(absDetail, Scalar(config.threshold), mask, Core.CMP_GT)
    absDetail.release()

    val sharpened = Mat()
    Core.addWeighted(lum, 1.0, detail, config.amount, 0.0, sharpened)
    Core.max(sharpened, Scalar(0.0), sharpened)
    Core.min(sharpened, Scalar(1.0), sharpened)

    val result = Mat()
    val ratio = Mat()
    Core.max(lum, Scalar(1e-6), lum)
    Core.divide(sharpened, lum, ratio)

    val channels = mutableListOf<Mat>()
    Core.split(floatMat, channels)
    for (ch in channels) {
        Core.multiply(ch, ratio, ch)
        Core.max(ch, Scalar(0.0), ch)
        Core.min(ch, Scalar(1.0), ch)
    }
    Core.merge(channels, result)
    result.convertTo(result, CvType.CV_8UC3, 255.0)

    floatMat.release(); lum.release(); blurred.release()
    detail.release(); sharpened.release(); ratio.release()
    mask.release(); channels.forEach { it.release() }

    return result
}

// ── 7. Smart Noise Reduction (adaptive) ──────────────────────────────────
// PhotonCamera's SmartNR: estimates noise level then applies
// adaptive bilateral filtering strength based on local content.

fun smartNoiseReduction(
    bgr: Mat,
    strength: Double = 1.0
): Mat {
    val floatMat = Mat()
    bgr.convertTo(floatMat, CvType.CV_32F, 1.0 / 255.0)

    val noiseModel = estimateNoiseModel(floatMat)
    val noiseLevel = sqrt(noiseModel.noiseS * 0.5 + noiseModel.noiseO)

    val sigmaColor = (noiseLevel * 200.0 * strength).coerceIn(5.0, 80.0)
    val sigmaSpace = (noiseLevel * 100.0 * strength).coerceIn(3.0, 40.0)

    val denoised = Mat()
    Imgproc.bilateralFilter(floatMat, denoised, 5, sigmaColor / 255.0, sigmaSpace)

    val lum = Mat()
    val denoisedLum = Mat()
    Imgproc.cvtColor(floatMat, lum, Imgproc.COLOR_RGB2GRAY)
    Imgproc.cvtColor(denoised, denoisedLum, Imgproc.COLOR_RGB2GRAY)

    val ratio = Mat()
    Core.max(lum, Scalar(1e-6), lum)
    Core.divide(denoisedLum, lum, ratio)

    val result = Mat()
    val channels = mutableListOf<Mat>()
    Core.split(floatMat, channels)
    for (ch in channels) {
        Core.multiply(ch, ratio, ch)
    }
    Core.merge(channels, result)
    result.convertTo(result, CvType.CV_8UC3, 255.0)

    floatMat.release(); denoised.release()
    lum.release(); denoisedLum.release(); ratio.release()
    channels.forEach { it.release() }

    return result
}

// ── 8. Lens Distortion Correction ────────────────────────────────────────
// Corrects radial lens distortion using division model.

data class LensCorrectionConfig(
    val k1: Double = -0.15,  // barrel distortion
    val k2: Double = 0.0     // higher-order
)

fun correctLensDistortion(
    bgr: Mat,
    config: LensCorrectionConfig = LensCorrectionConfig()
): Mat {
    val h = bgr.rows(); val w = bgr.cols()
    val cx = w / 2.0; val cy = h / 2.0
    val maxR = sqrt(cx * cx + cy * cy)

    // Claude: zoom in just enough that no output pixel samples outside the source,
    // otherwise the border shows up as curved seams along the edges.
    val zoom = (0..20).maxOf { i ->
        val r2 = (i / 20.0) * (i / 20.0)
        1.0 / (1.0 + config.k1 * r2 + config.k2 * r2 * r2)
    }.coerceAtLeast(1.0)

    return remapSmoothly(bgr, Core.BORDER_REFLECT) { x, y, out ->
        val dx = (x - cx) / maxR; val dy = (y - cy) / maxR
        val r2 = dx * dx + dy * dy
        val radial = 1.0 + config.k1 * r2 + config.k2 * r2 * r2
        out[0] = cx + dx * maxR / (radial * zoom)
        out[1] = cy + dy * maxR / (radial * zoom)
    }
}

// ── 9. Smart Frame Selection (lightweight gyro proxy) ────────────────────
// Drops frames clearly blurrier (lower Laplacian variance) than another frame of the same exposure.
// This is a CPU-based approximation of PhotonCamera's gyro-based
// unlucky frame rejection.

/**
 * Returns [mats] without the frames that are under 75 % as sharp as a frame of similar exposure (within half a stop,
 * by [exposures]).
 *
 * The sharpest frame of each exposure is always kept, so a bracket never loses its darkest or brightest exposure.
 */
fun selectSharpestFrames(mats: List<Mat>, exposures: List<Double>): List<Mat> {
    val sharpness = mats.map { mat ->
        val gray = Mat()
        if (mat.channels() > 1) {
            Imgproc.cvtColor(mat, gray, Imgproc.COLOR_RGB2GRAY)
        } else {
            mat.copyTo(gray)
        }
        val lap = Mat()
        Imgproc.Laplacian(gray, lap, CvType.CV_32F)
        val mean = MatOfDouble()
        val stddev = MatOfDouble()
        Core.meanStdDev(lap, mean, stddev)
        // Claude: Laplacian energy scales with brightness, so divide it out
        val brightness = Core.mean(gray).`val`[0].coerceAtLeast(1.0)
        val score = (stddev.toArray().firstOrNull() ?: 0.0) / brightness
        gray.release(); lap.release(); mean.release(); stddev.release()
        score
    }
    val kept = mats.indices.filter { i ->
        val best = mats.indices.filter { j -> abs(log2(exposures[j] / exposures[i])) < 0.5 }.maxOf { sharpness[it] }
        sharpness[i] >= 0.75 * best
    }
    Log.d(TAG, "Smart frame selection: ${mats.size}→${kept.size} frames")
    return kept.map { mats[it] }
}

// ── 10. Wavelet Denoising (DCT-based frequency attenuation) ──────────────
// Simple approximation: decompose into frequency bands using pyramids,
// attenuate high-frequency noise.

fun waveletDenoise(
    bgr: Mat,
    strength: Double = 0.5
): Mat {
    val floatMat = Mat()
    bgr.convertTo(floatMat, CvType.CV_32F, 1.0 / 255.0)

    val lum = Mat()
    Imgproc.cvtColor(floatMat, lum, Imgproc.COLOR_RGB2GRAY)

    val levels = 4
    val pyramid = buildLaplacianPyramid(lum, levels)

    // Attenuate finest levels (high-frequency noise)
    for (level in 0 until min(2, levels)) {
        val attenuation = 1.0 - strength * (1.0 - level.toDouble() / levels)
        Core.multiply(pyramid.laplace[level], Scalar(attenuation), pyramid.laplace[level])
    }

    // Reconstruct
    var recon = pyramid.gauss[levels].clone()
    for (level in levels - 1 downTo 0) {
        val up = Mat()
        Imgproc.pyrUp(recon, up, pyramid.gauss[level].size())
        val temp = Mat()
        Core.add(up, pyramid.laplace[level], temp)
        recon.release(); recon = temp; up.release()
    }

    val ratio = Mat()
    Core.max(lum, Scalar(1e-6), lum)
    Core.divide(recon, lum, ratio)

    val result = Mat()
    val channels = mutableListOf<Mat>()
    Core.split(floatMat, channels)
    for (ch in channels) {
        Core.multiply(ch, ratio, ch)
        Core.max(ch, Scalar(0.0), ch); Core.min(ch, Scalar(1.0), ch)
    }
    Core.merge(channels, result)
    result.convertTo(result, CvType.CV_8UC3, 255.0)

    floatMat.release(); lum.release(); recon.release()
    ratio.release(); channels.forEach { it.release() }
    pyramid.gauss.forEach { it.release() }; pyramid.laplace.forEach { it.release() }

    return result
}

// ── Shared tone-mapping helpers ───────────────────────────────────────────

/** Returns the [p] quantile (0..1) of a single-channel float [mat], estimated on a copy shrunk to at most 256 px. */
internal fun percentile(mat: Mat, p: Double): Double {
    val scale = 256.0 / max(mat.rows(), mat.cols())
    val small = Mat()
    if (scale < 1.0) Imgproc.resize(mat, small, Size(), scale, scale, Imgproc.INTER_AREA) else mat.copyTo(small)
    val values = FloatArray(small.rows() * small.cols())
    small.get(0, 0, values)
    small.release()
    values.sort()
    return values[((values.size - 1) * p).toInt()].toDouble()
}

/**
 * Writes `(C / lum)^saturation * newLum` per channel of [rgb] into [output], clamped to 0..1.
 * [saturation] 1 keeps colours as they were, lower values desaturate.
 */
internal fun recolor(rgb: Mat, lum: Mat, newLum: Mat, saturation: Double, output: Mat) {
    val channels = mutableListOf<Mat>()
    Core.split(rgb, channels)
    for (ch in channels) {
        Core.divide(ch, lum, ch)
        Core.max(ch, Scalar(0.0), ch)
        Core.pow(ch, saturation, ch)
        Core.multiply(ch, newLum, ch)
        Core.min(ch, Scalar(1.0), ch)
    }
    Core.merge(channels, output)
    channels.forEach { it.release() }
}
