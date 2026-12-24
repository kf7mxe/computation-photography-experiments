package com.kf7mxe.prescent.views

import android.content.ContentValues
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.ExifInterface
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import com.lightningkite.kiteui.views.AndroidAppContext
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import org.opencv.android.Utils
import org.opencv.calib3d.Calib3d
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.DMatch
import org.opencv.core.KeyPoint
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfDMatch
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfKeyPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.features2d.DescriptorMatcher
import org.opencv.features2d.ORB
import org.opencv.imgproc.Imgproc
import org.opencv.photo.AlignMTB
import org.opencv.photo.CalibrateDebevec
import org.opencv.photo.MergeDebevec
import org.opencv.photo.MergeMertens
import org.opencv.photo.Photo
import org.opencv.photo.TonemapDrago
import org.opencv.photo.TonemapMantiuk
import org.opencv.photo.TonemapReinhard
import org.opencv.video.Video
import java.io.File
import java.io.FileOutputStream
import kotlin.math.max
import kotlin.math.min

actual suspend fun processHdr(images: List<String>, settings: HdrSettings, maxSize: Int): String? {
    var path: String? = null
    renderHdr(images, settings, maxSize, listOf(settings.algorithm)) { _, p -> path = p }
    return path
}

actual suspend fun previewHdrAlgorithms(
    images: List<String>,
    settings: HdrSettings,
    maxSize: Int,
    algorithms: List<String>,
    onResult: (algorithm: String, path: String?) -> Unit,
): Unit = renderHdr(images, settings, maxSize, algorithms, onResult)

/**
 * Runs the steps every algorithm shares (decode, clean-up, alignment, deghosting) once, then renders each of
 * [algorithms] with [baseSettings] and reports its saved path, or `null` if it failed, to [onResult] on the
 * main thread.
 */
private suspend fun renderHdr(
    images: List<String>,
    baseSettings: HdrSettings,
    maxSize: Int,
    algorithms: List<String>,
    onResult: (algorithm: String, path: String?) -> Unit,
): Unit = withContext(Dispatchers.IO) {
    // The body keeps reading the tuning knobs as plain names via with(settings);
    // its original indentation is left flat to keep this refactor's diff small.
    with(baseSettings) {
    val context = AndroidAppContext.applicationCtx
    val mats = mutableListOf<Mat>()
    val isPreview = maxSize > 0

    Log.d("HdrProcessor", "Starting HDR ($algorithm) with ${images.size} images, surreal=$surrealAmount, preview=$isPreview")

    // Track all pipeline-created Mats for guaranteed cleanup
    val _track = mutableListOf<Mat>()
    fun track(m: Mat): Mat { _track.add(m); return m }
    fun trackAll(ms: List<Mat>) { _track.addAll(ms) }
    fun releaseAll() {
        val seen = mutableSetOf<Mat>()
        for (m in _track) { if (m !in seen) { try { m.release() } catch (_: Exception) {}; seen.add(m) } }
        _track.clear()
    }
    // Convenience: track Mat() constructor results inline
    fun trackedMat(): Mat = track(Mat())

    var resultMat: Mat? = null
    var ghostFree: Mat? = null

    // Claude: relative exposure (time × ISO) of each frame in mats, null when a file lacks the EXIF tags
    val exposures = mutableListOf<Double?>()

    try {
        for (imageUriString in images) {
            ensureActive()
            val options = BitmapFactory.Options()
            if (isPreview) {
                options.inJustDecodeBounds = true
                decodeBitmapFromSource(context, imageUriString, options)
                val w = options.outWidth; val h = options.outHeight
                var s = 1
                while (w / s > maxSize || h / s > maxSize) s *= 2
                options.inSampleSize = s
                options.inJustDecodeBounds = false
            }
            val bitmap = decodeBitmapFromSource(context, imageUriString, options)
                ?: run { Log.e("HdrProcessor", "Failed to decode $imageUriString"); return@withContext }
            val rgbaMat = Mat()
            Utils.bitmapToMat(bitmap, rgbaMat)
            bitmap.recycle()
            val rgbMat = Mat()
            Imgproc.cvtColor(rgbaMat, rgbMat, Imgproc.COLOR_RGBA2RGB)
            rgbaMat.release()
            val exif = openExif(context, imageUriString)
            exposures.add(exif?.let(::exifExposure))
            val upright = rotateUpright(rgbMat, exif?.let(::exifRotation) ?: 0)
            val sharp = if (enableShakeFix && !imageUriString.contains("://")) deblurByGyro(upright, gyroTraceFor(imageUriString)) else null
            if (sharp != null) upright.release()
            mats.add(sharp ?: upright)
        }
        System.gc()

        if (mats.size < 2) {
            mats.forEach { it.release() }
            return@withContext
        }
        // Claude: without EXIF (e.g. edited gallery images), assume ±2 EV spread evenly from darkest to brightest
        val frameExposures = if (exposures.all { it != null }) exposures.map { it!! }
        else {
            val byBrightness = mats.indices.sortedBy { Core.mean(mats[it]).`val`.take(3).sum() }
            val guess = DoubleArray(mats.size)
            byBrightness.forEachIndexed { rank, i -> guess[i] = Math.pow(2.0, -2.0 + 4.0 * rank / (mats.size - 1)) }
            guess.toList()
        }
        // Claude: later steps (deghost, joint denoise) expect frames ordered darkest to brightest
        val order = mats.indices.sortedBy { frameExposures[it] }
        val sortedMats = order.map { mats[it] }
        mats.clear(); mats.addAll(sortedMats)
        val sortedExposures = order.map { frameExposures[it] }
        Log.d("HdrProcessor", "Exposures: $sortedExposures (from EXIF: ${exposures.all { it != null }})")

        ensureActive()
        // Smart frame selection: drop blurry frames
        val filteredMats = if (smartFrameSelection && mats.size > 2) {
            val kept = selectSharpestFrames(mats, sortedExposures)
            for (m in mats) {
                if (m !in kept) {
                    m.release()
                }
            }
            kept
        } else mats
        Log.d("HdrProcessor", "Smart selection: ${mats.size} → ${filteredMats.size} frames")
        // Claude: every later step keeps frames one-to-one in order, so these stay matched to mergeFrames
        val mergeExposures = mats.indices.filter { mats[it] in filteredMats }.map { sortedExposures[it] }

        ensureActive()
        // Joint denoise: use well-exposed frame as guide to denoise underexposed
        val denoisedMats = if (enableJointDenoise) {
            Log.d("HdrProcessor", "Applying joint denoise")
            val results = jointDenoiseBracketPair(filteredMats)
            for (i in filteredMats.indices) {
                if (filteredMats[i] !== results[i]) {
                    filteredMats[i].release()
                }
            }
            trackAll(results)
            results
        } else filteredMats

        // Per-frame pre-processing (hot pixel, CA, lens distortion)
        // Claude: each frame's result is tracked as soon as it exists, so cancelling mid-way still frees it
        val preprocessed = denoisedMats.map { mat ->
            ensureActive()
            var m = mat
            if (enableHotPixelFix) {
                Log.d("HdrProcessor", "Applying hot pixel fix")
                val next = detectAndFixHotPixels(m)
                if (m !== mat) m.release()
                m = next
            }
            if (enableCACorrection) {
                Log.d("HdrProcessor", "Applying chromatic aberration correction")
                val next = correctChromaticAberration(m)
                if (m !== mat) m.release()
                m = next
            }
            if (enableLensCorrection) {
                Log.d("HdrProcessor", "Applying lens distortion correction")
                val next = correctLensDistortion(m)
                if (m !== mat) m.release()
                m = next
            }
            if (m !== mat) track(m)
            m
        }
        for (i in denoisedMats.indices) {
            if (denoisedMats[i] !== preprocessed[i]) denoisedMats[i].release()
        }

        ensureActive()
        val alignedMats = alignImages(preprocessed, alignment)
        for (i in preprocessed.indices) {
            if (preprocessed[i] !== alignedMats[i]) {
                preprocessed[i].release()
            }
        }
        trackAll(alignedMats)
        // Originals are either already released by the replace-guards above or still
        // aliased by alignedMats; releasing them here would free Mats still in use.

        ensureActive()
        val croppedMats = if (cropAfterAlignment) cropValidRegion(alignedMats) else alignedMats
        trackAll(croppedMats)
        if (cropAfterAlignment) {
            for (i in alignedMats.indices) {
                if (alignedMats[i] !== croppedMats[i]) {
                    alignedMats[i].release()
                }
            }
        }
        if (croppedMats.size < 2) {
            croppedMats.forEach { it.release() }
            return@withContext
        }

        ensureActive()
        // Ghost removal works on the frames before merging so every algorithm benefits
        val mergeFrames = if (ghostingStrength > 0.01f) deghostFrames(croppedMats, ghostingStrength).also { trackAll(it) } else croppedMats
        // Claude: the Debevec radiance map is shared by several algorithms; build it on first use only
        var radianceCache: Mat? = null
        fun radiance(): Mat = radianceCache ?: track(debevecRadiance(mergeFrames, mergeExposures)).also { radianceCache = it }
        for (alg in algorithms) with(baseSettings.copy(algorithm = alg)) {
        // Claude: one failing algorithm shouldn't stop the rest from rendering
        ensureActive()
        val path = try { run render@{
        resultMat = trackedMat()
        when (algorithm) {
            "Hybrid" -> {
                hybridToneMap(radiance(), resultMat, surrealAmount,
                    gamma, intensity, lightAdaptation, colorAdaptation,
                    fattalAlpha, fattalBeta, fattalColorSaturation)
            }
            "Contrast Optimizer" -> {
                contrastOptimizer(mergeFrames, resultMat, surrealAmount,
                    contrastWeight, saturationWeight, exposureWeight,
                    fattalAlpha, fattalBeta)
            }
            "Durand" -> {
                durandToneMap(radiance(), resultMat, surrealAmount,
                    gamma, saturationWeight, fattalAlpha)
            }
            "CLAHE Boost" -> {
                claheToneMap(mergeFrames, resultMat, surrealAmount,
                    contrastWeight, saturationWeight, exposureWeight)
            }
            "Mertens" -> {
                val merger = Photo.createMergeMertens(contrastWeight, saturationWeight, exposureWeight)
                merger.process(mergeFrames, resultMat)
            }
            "Pyramid Fusion" -> {
                try {
                    val cfg = PyramidMergeConfig(noiseStrength = pyramidNoiseStrength.toDouble())
                    val pyramidResult = laplacianPyramidFusion(mergeFrames, mergeExposures, cfg)
                    if (pyramidResult.empty()) {
                        Log.e("HdrProcessor", "laplacianPyramidFusion returned empty Mat!")
                        // Fall back to Mertens
                        val merger = Photo.createMergeMertens(contrastWeight, saturationWeight, exposureWeight)
                        merger.process(mergeFrames, resultMat)
                    } else {
                        pyramidResult.convertTo(resultMat, CvType.CV_32FC3, 1.0 / 255.0)
                        pyramidResult.release()
                    }
                } catch (e: Throwable) {
                    if (e is CancellationException) throw e
                    Log.e("HdrProcessor", "Pyramid Fusion failed, falling back to Mertens", e)
                    val merger = Photo.createMergeMertens(contrastWeight, saturationWeight, exposureWeight)
                    merger.process(mergeFrames, resultMat)
                }
            }
            "Guided Fusion" -> {
                val cfg = GuidedFusionConfig(
                    levels = guidedFusionLevels,
                    sigmaColor = guidedFusionSigmaColor.toDouble(),
                    sigmaSpace = guidedFusionSigmaSpace.toDouble()
                )
                val guidedResult = multiScaleGuidedFusion(mergeFrames, cfg)
                guidedResult.convertTo(resultMat, CvType.CV_32FC3, 1.0 / 255.0)
                guidedResult.release()
            }
            "Retinex" -> {
                val cfg = RetinexConfig(
                    gaussianSigma = retinexSigma.toDouble(),
                    compression = retinexCompression.toDouble(),
                    gamma = retinexGamma.toDouble()
                )
                val retinexResult = retinexToneMap(mergeFrames, cfg)
                retinexResult.convertTo(resultMat, CvType.CV_32FC3, 1.0 / 255.0)
                retinexResult.release()
            }
            "Saliency Fusion" -> {
                val cfg = SaliencyFusionConfig(
                    saliencyWeight = saliencyWeight.toDouble(),
                    contrastWeight = contrastWeight.toDouble(),
                    saturationWeight = saturationWeight.toDouble(),
                    exposureWeight = exposureWeight.toDouble()
                )
                val salResult = saliencyWeightedFusion(mergeFrames, cfg)
                salResult.convertTo(resultMat, CvType.CV_32FC3, 1.0 / 255.0)
                salResult.release()
            }
            "Reinhard", "Drago", "Mantiuk", "Fattal", "iCam06" -> {
                val hdr = radiance()
                when (algorithm) {
                    "Reinhard" -> {
                        val tonemap = Photo.createTonemapReinhard().apply {
                            setGamma(gamma); setIntensity(intensity)
                            setLightAdaptation(lightAdaptation); setColorAdaptation(colorAdaptation)
                        }
                        tonemap.process(hdr, resultMat)
                    }
                    "Drago" -> {
                        val tonemap = Photo.createTonemapDrago().apply {
                            setGamma(gamma); setSaturation(saturationWeight); setBias(dragoBias)
                        }
                        tonemap.process(hdr, resultMat)
                    }
                    "Mantiuk" -> {
                        val tonemap = Photo.createTonemapMantiuk().apply {
                            setGamma(gamma); setSaturation(saturationWeight); setScale(mantiukScale)
                        }
                        tonemap.process(hdr, resultMat)
                    }
                    "Fattal" -> {
                        fattalToneMap(hdr, resultMat, fattalAlpha, fattalBeta, fattalColorSaturation)
                        Core.pow(resultMat, 1.0 / gamma, resultMat)
                    }
                    "iCam06" -> {
                        icam06ToneMap(hdr, resultMat, icam06ChromaticAdaptation, icam06LocalAdaptation, saturationWeight)
                        Core.pow(resultMat, 1.0 / gamma, resultMat)
                    }
                }
            }
            else -> {
                val merger = Photo.createMergeMertens(contrastWeight, saturationWeight, exposureWeight)
                merger.process(mergeFrames, resultMat)
            }
        }
        if (resultMat.empty()) {
            resultMat.release()
            return@render null
        }

        ensureActive()
        ghostFree = resultMat

        // Post-processing on uint8 (smart NR, contrast sharpening, dehaze, artistic)
        var post8 = track(Mat())
        ghostFree?.let {
            it.convertTo(post8, CvType.CV_8UC3, 255.0)
            it.release(); ghostFree = null
        }

        if (enableSmartNR) {
            Log.d("HdrProcessor", "Applying smart noise reduction")
            val next = track(smartNoiseReduction(post8))
            post8.release(); post8 = next
        }
        ensureActive()
        if (enableContrastSharpening) {
            Log.d("HdrProcessor", "Applying contrast limited sharpening")
            val next = track(contrastLimitedSharpening(post8))
            post8.release(); post8 = next
        }
        ensureActive()
        if (enableDehaze) {
            Log.d("HdrProcessor", "Applying dark channel prior dehazing")
            val next = track(darkChannelPriorDehaze(post8, DehazeConfig(
                patchSize = dehazePatchSize, omega = dehazeOmega.toDouble()
            )))
            post8.release(); post8 = next
        }
        ensureActive()
        if (superResolutionScale > 1) {
            Log.d("HdrProcessor", "Upscaling ${superResolutionScale}x")
            val next = track(upscaleImage(post8, superResolutionScale))
            post8.release(); post8 = next
        }
        ensureActive()
        if (artisticEffect != "None") {
            Log.d("HdrProcessor", "Applying artistic effect: $artisticEffect")
            val effect = when (artisticEffect) {
                "Orton" -> ArtisticEffect.ORTON
                "Miniature" -> ArtisticEffect.MINIATURE
                "Bokeh" -> ArtisticEffect.BOKEH
                else -> null
            }
            if (effect != null) {
                val next = track(applyArtisticEffect(post8, ArtisticConfig(
                    effect = effect,
                    ortonBlurRadius = artisticOrtonBlurRadius,
                    ortonOpacity = artisticOrtonOpacity.toDouble(),
                    miniatureFocusY = artisticMiniatureFocusY.toDouble(),
                    miniatureBlurHeight = artisticMiniatureBlurHeight.toDouble(),
                    bokehRadius = artisticBokehRadius
                )))
                post8.release(); post8 = next
            }
        }

        ensureActive()
        val finalMat = post8
        val resultBitmap = Bitmap.createBitmap(finalMat.cols(), finalMat.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(finalMat, resultBitmap)
        finalMat.release()

        val savedPath = if (isPreview) {
            val previewFile = File(context.cacheDir, "hdr_preview_${algorithm.replace(' ', '_')}_${System.currentTimeMillis()}.jpg")
            FileOutputStream(previewFile).use { out ->
                resultBitmap.compress(Bitmap.CompressFormat.JPEG, 85, out)
            }
            previewFile.absolutePath
        } else {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                // Claude: the Debevec radiance holds how bright the highlights really were, whichever algorithm
                // made the picture; fusion algorithms have none, so a quarter-size one is enough for the gain map
                val hdr = radianceCache ?: run {
                    val small = mergeFrames.map { f -> Mat().also { Imgproc.resize(f, it, Size(), 0.25, 0.25, Imgproc.INTER_AREA) } }
                    debevecRadiance(small, mergeExposures).also { small.forEach { it.release() } }
                }
                attachGainmap(resultBitmap, hdr)
                if (hdr !== radianceCache) hdr.release()
            }
            saveJpegToGallery(resultBitmap, "hdr_$algorithm", images.first())
        }
        resultBitmap.recycle()
        Log.d("HdrProcessor", "HDR complete: $savedPath")
        System.gc()
        savedPath
        } } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            Log.e("HdrProcessor", "$alg failed", e)
            null
        }
        withContext(Dispatchers.Main) { onResult(alg, path) }
        }
        croppedMats.forEach { it.release() }
        if (mergeFrames !== croppedMats) mergeFrames.forEach { it.release() }
    } catch (e: CancellationException) {
        throw e
    } catch (e: Throwable) {
        Log.e("HdrProcessor", "HDR processing failed", e)
    } finally {
        releaseAll()
        mats.forEach { it.release() }
        resultMat?.release()
        ghostFree?.release()
        System.gc()
    }
    }
}

// ── Hybrid: Reinhard (base) + unsharp mask detail on luminance ────────────
//
// Correct approach: tone-map ONCE with Reinhard for natural colors, then
// apply unsharp mask on luminance only. This preserves hue while enhancing
// local contrast — the same technique Photoshop/Lightroom use for "Clarity".

private fun hybridToneMap(
    hdrMat: Mat, output: Mat,
    surrealAmount: Float,
    gamma: Float, intensity: Float, lightAdaptation: Float, colorAdaptation: Float,
    detailRadius: Float, detailStrength: Float, colorSaturation: Float
) {
    Log.d("HdrProcessor", "Hybrid tone map (surreal=$surrealAmount)")

    // 2. Reinhard tone map → natural base
    val base = Mat()
    val tonemap = Photo.createTonemapReinhard().apply {
        setGamma(gamma); setIntensity(intensity)
        setLightAdaptation(lightAdaptation); setColorAdaptation(colorAdaptation)
    }
    tonemap.process(hdrMat, base)

    // 3. Extract luminance
    val lum = Mat()
    Imgproc.cvtColor(base, lum, Imgproc.COLOR_RGB2GRAY)

    // 4. Unsharp mask on luminance
    val kSize = ((detailRadius * 200.0 * lum.previewShrink() + 3.0).toInt() or 1).coerceIn(3, 101)
    val blurred = Mat()
    Imgproc.GaussianBlur(lum, blurred, Size(kSize.toDouble(), kSize.toDouble()), 0.0)

    val detail = Mat()
    Core.subtract(lum, blurred, detail)

    val amount = (surrealAmount * detailStrength * 3.0f).coerceAtMost(5.0f)
    val enhanced = Mat()
    Core.addWeighted(lum, 1.0, detail, amount.toDouble(), 0.0, enhanced)
    Core.max(enhanced, Scalar(1e-6), enhanced)
    Core.max(lum, Scalar(1e-6), lum)

    // 5. ratio = enhanced / lum (hue-preserving multiplier)
    val ratio = Mat()
    Core.divide(enhanced, lum, ratio)

    // Saturation boost: gamma on ratio reduces its effect on color saturation
    Core.pow(ratio, (1.0 - colorSaturation * 0.4).toDouble(), ratio)

    // 6. Apply ratio to all RGB channels
    val channels = mutableListOf<Mat>()
    Core.split(base, channels)
    for (ch in channels) {
        Core.multiply(ch, ratio, ch)
    }
    Core.merge(channels, output)

    base.release(); lum.release(); blurred.release()
    detail.release(); enhanced.release(); ratio.release()
    channels.forEach { it.release() }
}

// ── Contrast Optimizer: Mertens (clean) + unsharp mask on luminance ────────
//
// Correct approach: Mertens fusion first (halo-free, photorealistic), then
// unsharp mask on luminance only for local contrast enhancement.

private fun contrastOptimizer(
    mats: List<Mat>, output: Mat,
    surrealAmount: Float,
    contrastWeight: Float, saturationWeight: Float, exposureWeight: Float,
    detailRadius: Float, detailStrength: Float
) {
    Log.d("HdrProcessor", "Contrast Optimizer (surreal=$surrealAmount)")

    // 1. Mertens exposure fusion → clean, halo-free base
    val base = Mat()
    val merger = Photo.createMergeMertens(contrastWeight, saturationWeight, exposureWeight)
    merger.process(mats, base)

    // 2. Extract luminance
    val lum = Mat()
    Imgproc.cvtColor(base, lum, Imgproc.COLOR_RGB2GRAY)

    // 3. Unsharp mask on luminance
    val kSize = ((detailRadius * 200.0 * lum.previewShrink() + 3.0).toInt() or 1).coerceIn(3, 101)
    val blurred = Mat()
    Imgproc.GaussianBlur(lum, blurred, Size(kSize.toDouble(), kSize.toDouble()), 0.0)

    val detail = Mat()
    Core.subtract(lum, blurred, detail)

    val amount = (surrealAmount * detailStrength * 2.5f).coerceAtMost(4.0f)
    val enhanced = Mat()
    Core.addWeighted(lum, 1.0, detail, amount.toDouble(), 0.0, enhanced)
    Core.max(enhanced, Scalar(1e-6), enhanced)
    Core.max(lum, Scalar(1e-6), lum)

    // 4. ratio = enhanced / lum
    val ratio = Mat()
    Core.divide(enhanced, lum, ratio)

    // 5. Apply to all RGB channels
    val channels = mutableListOf<Mat>()
    Core.split(base, channels)
    for (ch in channels) {
        Core.multiply(ch, ratio, ch)
    }
    Core.merge(channels, output)

    base.release(); lum.release(); blurred.release()
    detail.release(); enhanced.release(); ratio.release()
    channels.forEach { it.release() }
}

// ── Durand (Bilateral Filter): edge-preserving base/detail decomposition ──
//
// Durand & Dorsey 2002: separates HDR log-luminance into base (large-scale)
// and detail (small-scale) using a bilateral filter. The base is compressed
// to fit display range while detail is preserved/amplified.

private fun durandToneMap(
    hdrMat: Mat, output: Mat,
    surrealAmount: Float,
    gamma: Float, saturationWeight: Float,
    detailRadius: Float
) {
    Log.d("HdrProcessor", "Durand bilateral filter (surreal=$surrealAmount)")

    val eps = 1e-6

    val hdr32f = Mat()
    hdrMat.convertTo(hdr32f, CvType.CV_32F)

    // 2. Compute luminance
    val lum = Mat()
    Imgproc.cvtColor(hdr32f, lum, Imgproc.COLOR_RGB2GRAY)
    Core.add(lum, Scalar(eps), lum)

    // 3. Log luminance
    val logLum = Mat()
    Core.log(lum, logLum)

    // 4. Bilateral filter on log-luminance (edge-preserving base)
    val d = ((detailRadius * 60.0 * logLum.previewShrink() + 5.0).toInt() or 1).coerceIn(5, 65)
    // Claude: log-luminance spans a few units, so 0.4 is Durand & Dorsey's edge threshold (30 would be a plain blur)
    val sigmaColor = 0.4; val sigmaSpace = 30.0 * logLum.previewShrink()
    val baseLog = Mat()
    Imgproc.bilateralFilter(logLum, baseLog, d, sigmaColor, sigmaSpace)

    // 5. detail = logLum - baseLog
    val detailLog = Mat()
    Core.subtract(logLum, baseLog, detailLog)

    // 6. Compress base to ~40% of its range, amplify detail
    val compression = 0.4
    val detailBoost = 1.0 + surrealAmount * 2.0

    val compressedBase = Mat()
    Core.multiply(baseLog, Scalar(compression), compressedBase)

    val boostedDetail = Mat()
    Core.multiply(detailLog, Scalar(detailBoost), boostedDetail)

    val newLogLum = Mat()
    Core.add(compressedBase, boostedDetail, newLogLum)

    // 7. exp → linear luminance
    val newLum = Mat()
    Core.exp(newLogLum, newLum)

    // 8. Radiance has an arbitrary scale, so map its 99.5th percentile to white before recolouring
    Core.multiply(newLum, Scalar(1.0 / percentile(newLum, 0.995).coerceAtLeast(1e-6)), newLum)
    recolor(hdr32f, lum, newLum, saturationWeight.toDouble(), output)

    // Apply gamma correction
    val gammaInv = 1.0 / gamma.toDouble()
    Core.pow(output, gammaInv, output)

    hdr32f.release(); lum.release()
    logLum.release(); baseLog.release(); detailLog.release()
    compressedBase.release(); boostedDetail.release()
    newLogLum.release(); newLum.release()
}

// ── CLAHE Boost: Mertens + adaptive histogram equalization on luminance ──
//
// Uses Contrast Limited Adaptive Histogram Equalization on the luminance
// channel of a Mertens fusion base. CLAHE enhances local contrast without
// halo artifacts. surrealAmount blends between original and CLAHE output.

private fun claheToneMap(
    mats: List<Mat>, output: Mat,
    surrealAmount: Float,
    contrastWeight: Float, saturationWeight: Float, exposureWeight: Float
) {
    Log.d("HdrProcessor", "CLAHE Boost (surreal=$surrealAmount)")

    // 1. Mertens exposure fusion → clean base
    val base = Mat()
    val merger = Photo.createMergeMertens(contrastWeight, saturationWeight, exposureWeight)
    merger.process(mats, base)

    // 2. Convert to 8-bit for CLAHE (CLAHE works on 8-bit integer)
    val base8 = Mat()
    base.convertTo(base8, CvType.CV_8UC3, 255.0)

    // 3. Extract luminance → Lab L channel
    val lab = Mat()
    Imgproc.cvtColor(base8, lab, Imgproc.COLOR_RGB2Lab)
    val labChannels = mutableListOf<Mat>()
    Core.split(lab, labChannels)
    val lOrig = labChannels[0].clone()

    // 4. Apply CLAHE on L channel
    val clahe = Imgproc.createCLAHE(2.0, Size(8.0, 8.0))
    val lEnhanced = Mat()
    clahe.apply(lOrig, lEnhanced)

    // 5. Blend original and CLAHE-enhanced by surrealAmount
    val lBlended = Mat()
    Core.addWeighted(lOrig, (1.0 - surrealAmount).toDouble(),
        lEnhanced, surrealAmount.toDouble(), 0.0, lBlended)

    // 6. Merge back and convert to RGB
    val resultChannels = listOf(lBlended, labChannels[1], labChannels[2])
    Core.merge(resultChannels, lab)
    val result = Mat()
    Imgproc.cvtColor(lab, result, Imgproc.COLOR_Lab2RGB)

    // 7. Convert back to float [0, 1] for consistent pipeline
    result.convertTo(output, CvType.CV_32FC3, 1.0 / 255.0)

    base.release(); base8.release(); lab.release()
    lOrig.release(); lEnhanced.release(); lBlended.release()
    result.release()
    labChannels.forEach { it.release() }
}

// ── Alignment ─────────────────────────────────────────────────────────────

private fun alignImages(mats: List<Mat>, method: String): List<Mat> {
    if (method == "Skip" || mats.size < 2) return mats
    return when (method) {
        "ECC" -> alignECC(mats)
        "Feature" -> alignFeature(mats)
        else -> alignMTB(mats)
    }
}

private fun alignMTB(mats: List<Mat>): List<Mat> {
    Log.d("HdrProcessor", "Aligning with MTB")
    val aligner = Photo.createAlignMTB()
    val aligned = mutableListOf<Mat>().also { out -> mats.forEach { _ -> out.add(Mat()) } }
    return try {
        aligner.process(mats, aligned)
        if (aligned.none { it.empty() }) {
            aligned
        } else {
            aligned.forEach { it.release() }; mats
        }
    } catch (e: Exception) {
        Log.e("HdrProcessor", "MTB alignment failed", e)
        aligned.forEach { it.release() }; mats
    }
}

/**
 * Returns [mats] warped onto the middle frame by ECC homographies, found coarse to fine: first at ~1000 px from a
 * phase-correlation guess of the shift, then refined at up to ~2000 px. Frames it can't align are kept as they are.
 */
private fun alignECC(mats: List<Mat>): List<Mat> {
    Log.d("HdrProcessor", "Aligning with ECC")
    val refIdx = mats.size / 2
    val size = mats[refIdx].size()
    val coarse = minOf(1.0, 1000.0 / maxOf(size.width, size.height))
    val fine = minOf(1.0, 2000.0 / maxOf(size.width, size.height))
    // Claude: ECC compares brightness patterns, so frames of different exposures still align
    fun gray(m: Mat, scale: Double) = Mat().also {
        Imgproc.cvtColor(m, it, Imgproc.COLOR_RGB2GRAY)
        if (scale < 1.0) Imgproc.resize(it, it, Size(), scale, scale, Imgproc.INTER_AREA)
        it.convertTo(it, CvType.CV_32F, 1.0 / 255)
    }
    /** Rescales homography [h] from pixels at scale [from] to pixels at scale [to]. */
    fun rescale(h: Mat, from: Double, to: Double) {
        val k = to / from
        h.put(0, 2, h.get(0, 2)[0] * k); h.put(1, 2, h.get(1, 2)[0] * k)
        h.put(2, 0, h.get(2, 0)[0] / k); h.put(2, 1, h.get(2, 1)[0] / k)
    }
    val refCoarse = gray(mats[refIdx], coarse); val refFine = gray(mats[refIdx], fine)
    val result = mats.mapIndexed { i, mat ->
        if (i == refIdx) return@mapIndexed mat.clone()
        val frameCoarse = gray(mat, coarse); val frameFine = gray(mat, fine)
        val warp = Mat.eye(3, 3, CvType.CV_32F)
        try {
            val shift = Imgproc.phaseCorrelate(refCoarse, frameCoarse)
            warp.put(0, 2, shift.x); warp.put(1, 2, shift.y)
            Video.findTransformECC(refCoarse, frameCoarse, warp, Video.MOTION_HOMOGRAPHY,
                TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 50, 1e-5), Mat(), 5)
            rescale(warp, coarse, fine)
            Video.findTransformECC(refFine, frameFine, warp, Video.MOTION_HOMOGRAPHY,
                TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 15, 1e-6), Mat(), 5)
            rescale(warp, fine, 1.0)
            // Claude: ECC returns the template→input map, so it must be applied inverted
            Mat().also { Imgproc.warpPerspective(mat, it, warp, size, Imgproc.INTER_LINEAR + Imgproc.WARP_INVERSE_MAP) }
        } catch (e: Exception) {
            Log.e("HdrProcessor", "ECC failed for image $i", e)
            mat.clone()
        } finally {
            warp.release(); frameCoarse.release(); frameFine.release()
        }
    }
    refCoarse.release(); refFine.release()
    return result
}

private fun alignFeature(mats: List<Mat>): List<Mat> {
    Log.d("HdrProcessor", "Aligning with Feature-based matching")
    val refIdx = mats.size / 2
    val orb = ORB.create(2000)
    val refGray = Mat()
    Imgproc.cvtColor(mats[refIdx], refGray, Imgproc.COLOR_RGB2GRAY)
    val refKp = MatOfKeyPoint()
    val refDesc = Mat()
    orb.detectAndCompute(refGray, Mat(), refKp, refDesc)
    val matcher = DescriptorMatcher.create(DescriptorMatcher.BRUTEFORCE_HAMMING)
    val result = mutableListOf<Mat>()
    try {
        mats.forEachIndexed { i, mat ->
            if (i == refIdx) { result.add(mat.clone()); return@forEachIndexed }
            val gray = Mat()
            val kp = MatOfKeyPoint()
            val desc = Mat()
            val matches = MatOfDMatch()
            try {
                Imgproc.cvtColor(mat, gray, Imgproc.COLOR_RGB2GRAY)
                orb.detectAndCompute(gray, Mat(), kp, desc)
                matcher.match(refDesc, desc, matches)
                val matchArr = matches.toArray()
                val goodMatches = if (matchArr.size >= 8) {
                    val minDist = matchArr.minOf { it.distance }
                    matchArr.filter { it.distance <= max(3.0f * minDist, 30.0f) }
                } else emptyList()
                if (goodMatches.size >= 8) {
                    val refKpArr = refKp.toArray()
                    val kpArr = kp.toArray()
                    val refArr = Array(goodMatches.size) { Point() }
                    val imgArr = Array(goodMatches.size) { Point() }
                    goodMatches.forEachIndexed { idx, dm ->
                        refArr[idx] = refKpArr[dm.queryIdx].pt
                        imgArr[idx] = kpArr[dm.trainIdx].pt
                    }
                    val refPts = MatOfPoint2f().apply { fromArray(*refArr) }
                    val imgPts = MatOfPoint2f().apply { fromArray(*imgArr) }
                    val mask = MatOfByte()
                    try {
                        val homography = Calib3d.findHomography(imgPts, refPts, Calib3d.RANSAC, 5.0, mask)
                        if (homography != null) {
                            val warped = Mat()
                            try {
                                Imgproc.warpPerspective(mat, warped, homography, mats[refIdx].size())
                            } catch (e: Exception) {
                                warped.release()
                                throw e
                            } finally {
                                homography.release()
                            }
                            result.add(warped)
                        } else {
                            result.add(mat.clone())
                        }
                    } finally {
                        refPts.release(); imgPts.release(); mask.release()
                    }
                } else {
                    result.add(mat.clone())
                }
            } finally {
                matches.release(); desc.release(); kp.release(); gray.release()
            }
        }
    } finally {
        refGray.release(); refKp.release(); refDesc.release()
    }
    return result
}

// ── Crop after alignment ──────────────────────────────────────────────────

private fun cropValidRegion(mats: List<Mat>): List<Mat> {
    if (mats.isEmpty()) return mats
    val h = mats[0].rows(); val w = mats[0].cols()
    // Claude: warped-in black borders are exact zeros, so every frame's valid area must be intersected
    var top = 0; var bottom = h
    var left = 0; var right = w
    mats.forEach { mat ->
        val gray = Mat()
        Imgproc.cvtColor(mat, gray, Imgproc.COLOR_RGB2GRAY)
        val mask = Mat()
        Core.compare(gray, Scalar(0.0), mask, Core.CMP_NE)
        val r = Imgproc.boundingRect(mask)
        if (r.area() > 0) {
            left = maxOf(left, r.x); top = maxOf(top, r.y)
            right = minOf(right, r.x + r.width); bottom = minOf(bottom, r.y + r.height)
        }
        gray.release(); mask.release()
    }
    // Small inset hides the interpolated edge pixels.
    val insetX = (w * 0.005).toInt(); val insetY = (h * 0.005).toInt()
    left += insetX; right -= insetX; top += insetY; bottom -= insetY
    val cropW = right - left; val cropH = bottom - top
    if (cropW <= 0 || cropH <= 0 || (cropW == w && cropH == h)) return mats
    val rect = org.opencv.core.Rect(left, top, cropW, cropH)
    return mats.map { Mat(it, rect) }
}

// ── Fattal Gradient Domain Tone Mapping ──────────────────────────────────

private fun fattalToneMap(
    rgb32f: Mat, output: Mat,
    alpha: Float, beta: Float, colorSat: Float
) {
    Log.d("HdrProcessor", "Fattal tone map (alpha=$alpha, beta=$beta, saturation=$colorSat)")

    val eps = 1e-6
    val lum = Mat()
    Imgproc.cvtColor(rgb32f, lum, Imgproc.COLOR_RGB2GRAY)
    Core.add(lum, Scalar(eps), lum)
    val logLum = Mat()
    Core.log(lum, logLum)

    // Build Gaussian pyramid
    val maxLevel = 5
    val gPyr = mutableListOf<Mat>()
    gPyr.add(logLum.clone())
    for (i in 1..maxLevel) {
        val down = Mat()
        Imgproc.pyrDown(gPyr[i - 1], down)
        gPyr.add(down)
    }

    // Build Laplacian pyramid and attenuate
    val lPyr = mutableListOf<Mat>()
    for (i in 0 until maxLevel) {
        val up = Mat()
        Imgproc.pyrUp(gPyr[i + 1], up, gPyr[i].size())
        val lap = Mat()
        Core.subtract(gPyr[i], up, lap)

        // Compute gradient magnitude at this level
        val gx = Mat(); val gy = Mat()
        Imgproc.Sobel(gPyr[i], gx, CvType.CV_32F, 1, 0, 3)
        Imgproc.Sobel(gPyr[i], gy, CvType.CV_32F, 0, 1, 3)
        val mag = Mat()
        Core.magnitude(gx, gy, mag)
        val maxVal = Core.minMaxLoc(mag).maxVal
        val threshold = alpha.toDouble() * maxVal

        // Build attenuation multiplier
        val atten = Mat()
        Core.divide(mag, Scalar(threshold), atten)
        Core.pow(atten, beta - 1.0, atten)
        val mask = Mat()
        Core.compare(mag, Scalar(threshold), mask, Core.CMP_LE)
        atten.setTo(Scalar(1.0), mask)

        Core.multiply(lap, atten, lap)
        lPyr.add(lap)
        gx.release(); gy.release(); mag.release(); atten.release(); mask.release(); up.release()
    }
    lPyr.add(gPyr[maxLevel].clone())

    // Reconstruct log luminance from attenuated pyramid
    var recon = lPyr[maxLevel].clone()
    for (i in maxLevel - 1 downTo 0) {
        val up = Mat()
        Imgproc.pyrUp(recon, up, gPyr[i].size())
        Core.add(up, lPyr[i], recon)
        up.release()
    }

    val outLum = Mat()
    Core.exp(recon, outLum)
    Core.subtract(outLum, Scalar(eps), outLum)
    Core.max(outLum, Scalar(0.0), outLum)
    Core.multiply(outLum, Scalar(1.0 / percentile(outLum, 0.995).coerceAtLeast(1e-6)), outLum)

    recolor(rgb32f, lum, outLum, colorSat.toDouble(), output)

    lum.release(); logLum.release(); recon.release(); outLum.release()
    gPyr.forEach { it.release() }; lPyr.forEach { it.release() }
}

// ── iCam06-style local adaptation ────────────────────────────────────────
// Luminance is compressed by its own blurred neighbourhood (Naka-Rushton style);
// colour follows as (C/L)^saturation, optionally pulled toward neutral by chromAdaptStrength.

private fun icam06ToneMap(
    rgb32f: Mat, output: Mat,
    chromAdaptStrength: Float, localAdaptKernel: Float, colorSat: Float
) {
    Log.d("HdrProcessor", "iCam06 (chromAdapt=${chromAdaptStrength}, localAdaptKernel=${localAdaptKernel}, saturation=${colorSat})")

    val eps = 1e-6
    val lum = Mat()
    Imgproc.cvtColor(rgb32f, lum, Imgproc.COLOR_RGB2GRAY)
    Core.max(lum, Scalar(eps), lum)
    // Claude: Debevec radiance has an arbitrary scale; the adaptation curve below assumes white ≈ 1
    Core.multiply(lum, Scalar(1.0 / percentile(lum, 0.995)), lum)

    val sigma = (localAdaptKernel * 0.05 * minOf(lum.rows(), lum.cols())).coerceAtLeast(1.0)
    val kSize = ((sigma * 4).toInt() or 1).coerceAtLeast(3)
    val local = Mat()
    Imgproc.GaussianBlur(lum, local, Size(kSize.toDouble(), kSize.toDouble()), sigma)
    Core.max(local, Scalar(eps), local)
    Core.pow(local, 0.7, local)

    val denom = Mat()
    Core.add(lum, local, denom)
    val lumOut = Mat()
    Core.divide(lum, denom, lumOut)
    Core.multiply(lumOut, Scalar(1.0 / percentile(lumOut, 0.995).coerceAtLeast(eps)), lumOut)

    // Chromatic adaptation: blend each channel toward the (normalised) luminance
    val scaledRgb = Mat()
    val radianceLum = Mat()
    Imgproc.cvtColor(rgb32f, radianceLum, Imgproc.COLOR_RGB2GRAY)
    Core.max(radianceLum, Scalar(eps), radianceLum)
    val a = chromAdaptStrength.toDouble()
    val grey = Mat()
    Imgproc.cvtColor(radianceLum, grey, Imgproc.COLOR_GRAY2RGB)
    Core.addWeighted(rgb32f, a, grey, 1.0 - a, 0.0, scaledRgb)

    recolor(scaledRgb, radianceLum, lumOut, colorSat.toDouble(), output)

    lum.release(); local.release(); denom.release(); lumOut.release()
    scaledRgb.release(); radianceLum.release(); grey.release()
}

// ── Utility Functions ─────────────────────────────────────────────────────

private fun decodeBitmapFromSource(
    context: android.content.Context, uriString: String, options: BitmapFactory.Options
): Bitmap? = try {
    if (uriString.startsWith("/")) BitmapFactory.decodeFile(uriString, options)
    else {
        val uri = Uri.parse(uriString)
        context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, options) }
    }
} catch (e: Exception) { Log.e("HdrProcessor", "decode failed for $uriString", e); null }

internal fun openExif(context: android.content.Context, uriString: String): ExifInterface? = try {
    if (uriString.startsWith("/")) ExifInterface(uriString)
    else context.contentResolver.openInputStream(Uri.parse(uriString))?.use { ExifInterface(it) }
} catch (e: Exception) { Log.e("HdrProcessor", "EXIF read failed for $uriString", e); null }

/** Returns how many degrees clockwise the image must turn to stand upright. */
internal fun exifRotation(exif: ExifInterface): Int =
    when (exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)) {
        ExifInterface.ORIENTATION_ROTATE_90 -> 90
        ExifInterface.ORIENTATION_ROTATE_180 -> 180
        ExifInterface.ORIENTATION_ROTATE_270 -> 270
        else -> 0
    }

/**
 * Returns [mat] turned [degrees] clockwise, releasing [mat] when a rotated copy is made.
 *
 * CameraX stores orientation as an EXIF tag instead of rotating pixels, and BitmapFactory ignores that tag.
 */
internal fun rotateUpright(mat: Mat, degrees: Int): Mat {
    val code = when (degrees) {
        90 -> Core.ROTATE_90_CLOCKWISE
        180 -> Core.ROTATE_180
        270 -> Core.ROTATE_90_COUNTERCLOCKWISE
        else -> return mat
    }
    val upright = Mat()
    Core.rotate(mat, upright, code)
    mat.release()
    return upright
}

/** Returns the light the sensor gathered (exposure time × ISO), or `null` when either tag is missing. */
private fun exifExposure(exif: ExifInterface): Double? {
    val time = exif.getAttributeDouble(ExifInterface.TAG_EXPOSURE_TIME, 0.0)
    val iso = exif.getAttributeInt(ExifInterface.TAG_ISO_SPEED_RATINGS, 0)
    return if (time > 0 && iso > 0) time * iso else null
}

/** Returns the Debevec radiance map (CV_32FC3) of [mats], whose relative exposures are [exposures]. */
private fun debevecRadiance(mats: List<Mat>, exposures: List<Double>): Mat {
    val times = MatOfFloat(*exposures.map { it.toFloat() }.toFloatArray())
    val response = Mat()
    Photo.createCalibrateDebevec().process(mats, response, times)
    val hdr = Mat()
    Photo.createMergeDebevec().process(mats, hdr, times, response)
    response.release(); times.release()
    return hdr
}
