package com.kf7mxe.prescent.views

import android.graphics.Bitmap
import android.graphics.Gainmap
import android.os.Build
import android.util.Log
import androidx.annotation.RequiresApi
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.nio.ByteBuffer
import kotlin.math.ln

/** Most an HDR screen brightens any pixel of a saved photo: 4x, two stops. */
private const val MAX_BOOST = 4.0

/** Linear light added before dividing, so near-black pixels don't give wild ratios. */
private const val EPSILON = 1.0 / 64

/**
 * Attaches a gain map to [sdr] so that, compressed as JPEG, it becomes an Ultra HDR photo whose highlights HDR
 * screens show up to 4x brighter, following [hdr]. SDR screens keep showing [sdr] unchanged.
 *
 * [hdr] is the same scene as linear RGB (`CV_32FC3`) at any size and scale: it is scaled so its mid-tones match
 * those of [sdr], and only what it holds brighter than [sdr] beyond that gets brighter. When [hdr] is `null`, the
 * HDR rendition is guessed from [sdr] by lifting its brightest tones. On failure [sdr] is left without a gain map.
 */
@RequiresApi(Build.VERSION_CODES.UPSIDE_DOWN_CAKE)
internal fun attachGainmap(sdr: Bitmap, hdr: Mat?) {
    try {
        val w = maxOf(1, sdr.width / 4); val h = maxOf(1, sdr.height / 4)
        val small = Bitmap.createScaledBitmap(sdr, w, h, true)
        val rgba = Mat(); Utils.bitmapToMat(small, rgba)
        if (small !== sdr) small.recycle()
        val rgb = Mat(); Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB)
        val sdrLinear = rgb.toLinear()
        val sdrLight = brightest(sdrLinear)
        val logRatio = Mat()
        if (hdr != null) {
            val hdrSmall = Mat(); Imgproc.resize(hdr, hdrSmall, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            val hdrLight = brightest(hdrSmall)
            Core.max(hdrLight, Scalar.all(0.0), hdrLight)
            Core.add(hdrLight, Scalar.all(EPSILON), hdrLight)
            val sdrPlus = Mat(); Core.add(sdrLight, Scalar.all(EPSILON), sdrPlus)
            Core.divide(hdrLight, sdrPlus, logRatio)
            Core.log(logRatio, logRatio)
            // Claude: hdr's scale is arbitrary; anchoring on sdr's mid-tones leaves them alone and lifts only what's brighter
            val midTones = Mat(); Core.inRange(sdrLight, Scalar.all(0.05), Scalar.all(0.5), midTones)
            val anchor = if (Core.countNonZero(midTones) > 0) Core.mean(logRatio, midTones).`val`[0] else 0.0
            Core.subtract(logRatio, Scalar.all(anchor), logRatio)
            listOf(hdrSmall, hdrLight, sdrPlus, midTones).forEach { it.release() }
        } else {
            // Claude: ratio = 1 + 3t², t going 0 to 1 over the top half of linear light, so only near-white gets lifted
            Core.subtract(sdrLight, Scalar.all(0.5), logRatio)
            Core.multiply(logRatio, Scalar.all(2.0), logRatio)
            Core.max(logRatio, Scalar.all(0.0), logRatio)
            Core.multiply(logRatio, logRatio, logRatio, MAX_BOOST - 1)
            Core.add(logRatio, Scalar.all(1.0), logRatio)
            Core.log(logRatio, logRatio)
        }
        Core.max(logRatio, Scalar.all(0.0), logRatio)
        Core.min(logRatio, Scalar.all(ln(MAX_BOOST)), logRatio)
        Imgproc.GaussianBlur(logRatio, logRatio, Size(0.0, 0.0), 1.5)
        val map8 = Mat(); logRatio.convertTo(map8, CvType.CV_8U, 255 / ln(MAX_BOOST))
        val bytes = ByteArray(w * h); map8.get(0, 0, bytes)
        listOf(rgba, rgb, sdrLinear, sdrLight, logRatio, map8).forEach { it.release() }

        val contents = Bitmap.createBitmap(w, h, Bitmap.Config.ALPHA_8)
        contents.copyPixelsFromBuffer(ByteBuffer.wrap(bytes))
        val max = MAX_BOOST.toFloat(); val eps = EPSILON.toFloat()
        sdr.gainmap = Gainmap(contents).apply {
            setRatioMin(1f, 1f, 1f)
            setRatioMax(max, max, max)
            setGamma(1f, 1f, 1f)
            setEpsilonSdr(eps, eps, eps)
            setEpsilonHdr(eps, eps, eps)
            setMinDisplayRatioForHdrTransition(1f)
            setDisplayRatioForFullHdr(max)
        }
    } catch (e: Exception) {
        Log.e("UltraHdr", "Couldn't make a gain map; saving plain SDR", e)
    }
}

/** Returns the largest of the three channels of the `CV_32FC3` [rgb] at each pixel. */
private fun brightest(rgb: Mat): Mat {
    val channels = mutableListOf<Mat>(); Core.split(rgb, channels)
    val out = Mat(); Core.max(channels[0], channels[1], out); Core.max(out, channels[2], out)
    channels.forEach { it.release() }
    return out
}
