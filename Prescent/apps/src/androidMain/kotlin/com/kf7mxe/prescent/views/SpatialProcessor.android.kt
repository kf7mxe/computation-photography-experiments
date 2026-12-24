package com.kf7mxe.prescent.views

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import com.lightningkite.kiteui.views.AndroidAppContext
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import org.opencv.android.Utils
import org.opencv.calib3d.Calib3d
import org.opencv.core.*
import org.opencv.features2d.DescriptorMatcher
import org.opencv.features2d.SIFT
import org.opencv.imgproc.Imgproc
import java.io.File
import java.io.FileOutputStream
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot

private const val TAG = "Spatial"

/*
 * Claude: works for both a two-lens pair (main + ultrawide, different fields of view) and two shots from one lens.
 * 1. The wider image is scaled, turned and shifted onto the narrower one, at the resolution both can support.
 * 2. Its colours are matched to the other eye's.
 * 3. Both are rectified, so every point sits on the same row in both eyes, then cropped to the area both cover.
 * Every output (side by side, anaglyph, depth) comes from the rectified pair. images[0] is shown as the left eye;
 * when the offsets say it is really the right one, depth is measured the other way round and a warning says so.
 */
actual suspend fun processSpatial(
    images: List<String>,
    maxPreviewSize: Int,
    rotation: Int,
    portraitFocus: Float,
    portraitBlur: Float,
): SpatialResult? = withContext(Dispatchers.IO) {
    val isPreview = maxPreviewSize > 0
    Log.d(TAG, "Processing ${images.size} images, preview=$isPreview, extra rotation=$rotation")
    if (images.size < 2) return@withContext null

    // Claude: every Mat created below is released in finally, whatever path is taken
    val live = java.util.Collections.newSetFromMap(java.util.IdentityHashMap<Mat, Boolean>())
    fun track(m: Mat): Mat = m.also { live.add(it) }

    try {
        val left = track(loadUpright(images[0], maxPreviewSize, rotation) ?: return@withContext null)
        val right = track(loadUpright(images[1], maxPreviewSize, rotation) ?: return@withContext null)
        ensureActive()

        val (eyeL, eyeR, coverage) = alignFieldOfView(left, right) ?: sameSize(left, right)
        track(eyeL); track(eyeR)
        val maskL = track(coverage)
        val maskR = track(coverage.clone())

        matchColors(eyeR, eyeL, maskR)
        ensureActive()

        val pairMatches = matchFeatures(eyeL, eyeR)
        ensureActive()
        val alignWarning = when {
            pairMatches == null -> "The two photos have too little in common to line up; retake with more detail in view"
            looksStacked(pairMatches) -> "The photos are offset up and down rather than sideways, so the lenses were stacked; retake holding the phone the other way"
            else -> null
        }
        val rect = pairMatches?.let { rectify(it, eyeL.size()) }
        if (rect != null) {
            for ((img, h) in listOf(eyeL to rect.h1, eyeR to rect.h2)) {
                Imgproc.warpPerspective(img, img, h, img.size())
            }
            Imgproc.warpPerspective(maskL, maskL, rect.h1, maskL.size(), Imgproc.INTER_NEAREST)
            Imgproc.warpPerspective(maskR, maskR, rect.h2, maskR.size(), Imgproc.INTER_NEAREST)
            rect.h1.release(); rect.h2.release()
        }
        // Claude: horizontal offsets between the eyes (left x minus right x) after rectification, for the depth search range
        val disparities = rect?.disparities ?: pairMatches?.let { m -> m.left.indices.map { m.left[it].x - m.right[it].x } } ?: emptyList()
        // Claude: seen from the left eye every point sits further right than from the right eye, so offsets are mostly positive
        val swapped = disparities.isNotEmpty() && disparities.sorted()[disparities.size / 2] < 0
        val warning = alignWarning
            ?: if (swapped) "The photos look like right eye first, so the 3D comes out inside out; tap Swap eyes" else null

        val both = track(Mat()); Core.bitwise_and(maskL, maskR, both)
        val crop = largestInnerRect(both)
        val l = track(eyeL.submat(crop).clone()); val r = track(eyeR.submat(crop).clone())
        Log.d(TAG, "Eyes ${l.cols()}x${l.rows()}, rectified=${rect != null}, ${disparities.size} matches")

        val fw = l.cols(); val fh = l.rows()
        val sbs = track(Mat(fh, fw * 2, l.type()))
        l.copyTo(sbs.colRange(0, fw)); r.copyTo(sbs.colRange(fw, fw * 2))

        // Claude: frames are RGB, so channel 0 is red: red from the left eye, green and blue from the right
        val anaglyph = track(Mat())
        val chL = mutableListOf<Mat>(); Core.split(l, chL)
        val chR = mutableListOf<Mat>(); Core.split(r, chR)
        Core.merge(listOf(chL[0], chR[1], chR[2]), anaglyph)
        (chL + chR).forEach { it.release() }

        ensureActive()
        // Claude: depth is measured from whichever eye really is the left one, so near stays near when the pair is swapped
        val (depthL, depthR) = if (swapped) r to l else l to r
        val near = nearness(depthL, depthR, if (swapped) disparities.map { -it } else disparities)?.also { (n, v) -> track(n); track(v) }
        ensureActive()
        val depth = near?.let { (n, v) -> track(depthColours(n, v, l.size())) }
        val portraitImage = near?.let { (n, v) -> track(portrait(depthL, n, v, portraitFocus, portraitBlur)) }

        val timestamp = System.currentTimeMillis()
        val cacheDir = AndroidAppContext.applicationCtx.cacheDir
        fun write(mat: Mat, name: String): String {
            val file = File(cacheDir, "spatial_${name}_$timestamp.jpg")
            val bmp = Bitmap.createBitmap(mat.cols(), mat.rows(), Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(mat, bmp)
            FileOutputStream(file).use { bmp.compress(Bitmap.CompressFormat.JPEG, 90, it) }
            bmp.recycle()
            return file.absolutePath
        }
        val result = SpatialResult(
            sideBySidePath = write(sbs, "sbs"),
            depthMapPath = depth?.let { write(it, "depth") },
            anaglyphPath = write(anaglyph, "anaglyph"),
            portraitPath = portraitImage?.let { write(it, "portrait") },
            warning = warning,
        )
        if (!isPreview) {
            val bmp = Bitmap.createBitmap(sbs.cols(), sbs.rows(), Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(sbs, bmp)
            saveJpegToGallery(bmp, "spatial", images[0])
            bmp.recycle()
            portraitImage?.let { previewOrSave(it, 0, "portrait", images[0]) }
        }
        result
    } catch (e: CancellationException) {
        throw e
    } catch (e: Exception) {
        Log.e(TAG, "Processing failed", e)
        null
    } finally {
        for (m in live) {
            try { m.release() } catch (_: Exception) {}
        }
    }
}

/** Returns the image at [path] as RGB, shrunk below [maxSize] when positive, turned upright plus [extraRotation]. */
internal fun loadUpright(path: String, maxSize: Int, extraRotation: Int): Mat? {
    val opts = BitmapFactory.Options()
    if (maxSize > 0) {
        opts.inJustDecodeBounds = true
        BitmapFactory.decodeFile(path, opts)
        var s = 1; while (opts.outWidth / s > maxSize || opts.outHeight / s > maxSize) s *= 2
        opts.inSampleSize = s; opts.inJustDecodeBounds = false
    }
    val bitmap = BitmapFactory.decodeFile(path, opts) ?: return null.also { Log.e(TAG, "Can't decode $path") }
    val rgba = Mat(); Utils.bitmapToMat(bitmap, rgba); bitmap.recycle()
    val rgb = Mat(); Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB); rgba.release()
    val exif = openExif(AndroidAppContext.applicationCtx, path)?.let(::exifRotation) ?: 0
    return rotateUpright(rgb, (exif + extraRotation) % 360)
}

/** Returns [a] and [b] resized to their common smallest size, with a full mask; used when the eyes can't be matched up. */
private fun sameSize(a: Mat, b: Mat): Triple<Mat, Mat, Mat> {
    val size = Size(minOf(a.cols(), b.cols()).toDouble(), minOf(a.rows(), b.rows()).toDouble())
    return Triple(
        Mat().also { Imgproc.resize(a, it, size) },
        Mat().also { Imgproc.resize(b, it, size) },
        Mat(size, CvType.CV_8UC1, Scalar.all(255.0)),
    )
}

/** Matched feature positions, at full resolution; `left[i]` and `right[i]` show the same point. */
internal class Matches(val left: List<Point>, val right: List<Point>)

/** Returns SIFT matches between the RGB images [a] and [b] that pass the ratio test, or `null` if under 20. */
internal fun matchFeatures(a: Mat, b: Mat): Matches? {
    val sift = SIFT.create(3000)
    fun features(img: Mat): Triple<List<KeyPoint>, Mat, Double> {
        val scale = minOf(1.0, 1200.0 / maxOf(img.cols(), img.rows()))
        val gray = Mat(); Imgproc.cvtColor(img, gray, Imgproc.COLOR_RGB2GRAY)
        if (scale < 1.0) Imgproc.resize(gray, gray, Size(), scale, scale, Imgproc.INTER_AREA)
        val kp = MatOfKeyPoint(); val desc = Mat()
        sift.detectAndCompute(gray, Mat(), kp, desc)
        gray.release()
        return Triple(kp.toList().also { kp.release() }, desc, scale)
    }
    val (kpA, descA, scaleA) = features(a)
    val (kpB, descB, scaleB) = features(b)
    if (descA.rows() < 2 || descB.rows() < 2) { descA.release(); descB.release(); return null }
    val knn = mutableListOf<MatOfDMatch>()
    DescriptorMatcher.create(DescriptorMatcher.BRUTEFORCE).knnMatch(descA, descB, knn, 2)
    val left = mutableListOf<Point>(); val right = mutableListOf<Point>()
    for (pair in knn) {
        val m = pair.toArray()
        pair.release()
        if (m.size < 2 || m[0].distance > 0.75 * m[1].distance) continue
        val pa = kpA[m[0].queryIdx].pt; val pb = kpB[m[0].trainIdx].pt
        left += Point(pa.x / scaleA, pa.y / scaleA); right += Point(pb.x / scaleB, pb.y / scaleB)
    }
    descA.release(); descB.release()
    Log.d(TAG, "Feature matches: ${left.size}")
    return if (left.size < 20) null else Matches(left, right)
}

/**
 * Returns [left] and [right] with the wider-angle one scaled, turned and shifted onto the other, both at the
 * resolution the wider one can support, plus a mask of where both have pixels; or `null` when they can't be matched.
 */
private fun alignFieldOfView(left: Mat, right: Mat): Triple<Mat, Mat, Mat>? {
    val m = matchFeatures(left, right) ?: return null
    val inliers = Mat()
    val pl = MatOfPoint2f(*m.left.toTypedArray()); val pr = MatOfPoint2f(*m.right.toTypedArray())
    val a = Calib3d.estimateAffinePartial2D(pl, pr, inliers, Calib3d.RANSAC, 3.0)
    pl.release(); pr.release()
    if (a == null || a.empty()) { inliers.release(); a?.release(); return null }
    // Claude: a maps left pixels to right pixels; its scale is right pixels per left pixel
    val scale = hypot(a.get(0, 0)[0], a.get(1, 0)[0])
    val angle = Math.toDegrees(atan2(a.get(1, 0)[0], a.get(0, 0)[0]))
    Log.d(TAG, "Left to right: scale ${"%.3f".format(scale)}, angle ${"%.2f".format(angle)}°, ${Core.countNonZero(inliers)} inliers")
    inliers.release()
    if (scale !in 0.2..5.0 || abs(angle) > 10) { a.release(); return null }

    // Claude: the narrower view is the reference; the output keeps only as many pixels as the wider one has there
    val leftIsNarrow = scale <= 1.0
    val toWide = if (leftIsNarrow) a else Mat().also { Imgproc.invertAffineTransform(a, it); a.release() }
    val out = minOf(1.0, if (leftIsNarrow) scale else 1 / scale)
    val narrow = if (leftIsNarrow) left else right
    val wide = if (leftIsNarrow) right else left
    val size = Size(narrow.cols() * out, narrow.rows() * out)
    val narrowOut = Mat(); Imgproc.resize(narrow, narrowOut, size, 0.0, 0.0, Imgproc.INTER_AREA)
    // Output pixel p is narrow pixel p / out, which the wide image shows at toWide(p / out)
    for (row in 0..1) for (col in 0..1) toWide.put(row, col, toWide.get(row, col)[0] / out)
    val wideOut = Mat()
    Imgproc.warpAffine(wide, wideOut, toWide, size, Imgproc.INTER_AREA + Imgproc.WARP_INVERSE_MAP)
    val wideMask = Mat(wide.size(), CvType.CV_8UC1, Scalar.all(255.0))
    val coverage = Mat()
    Imgproc.warpAffine(wideMask, coverage, toWide, size, Imgproc.INTER_NEAREST + Imgproc.WARP_INVERSE_MAP)
    wideMask.release(); toWide.release()
    return if (leftIsNarrow) Triple(narrowOut, wideOut, coverage) else Triple(wideOut, narrowOut, coverage)
}

/** Shifts [image]'s colours (in Lab, inside [mask]) to the mean and spread of [reference], so the eyes match. */
private fun matchColors(image: Mat, reference: Mat, mask: Mat) {
    val labI = Mat(); Imgproc.cvtColor(image, labI, Imgproc.COLOR_RGB2Lab)
    val labR = Mat(); Imgproc.cvtColor(reference, labR, Imgproc.COLOR_RGB2Lab)
    val mi = MatOfDouble(); val si = MatOfDouble(); val mr = MatOfDouble(); val sr = MatOfDouble()
    Core.meanStdDev(labI, mi, si, mask); Core.meanStdDev(labR, mr, sr, mask)
    val chans = mutableListOf<Mat>(); Core.split(labI, chans)
    for (c in 0..2) {
        val gain = sr.toArray()[c] / si.toArray()[c].coerceAtLeast(1e-3)
        chans[c].convertTo(chans[c], -1, gain, mr.toArray()[c] - mi.toArray()[c] * gain)
    }
    Core.merge(chans, labI)
    Imgproc.cvtColor(labI, image, Imgproc.COLOR_Lab2RGB)
    labI.release(); labR.release(); chans.forEach { it.release() }
    listOf(mi, si, mr, sr).forEach { it.release() }
}

/**
 * Returns `true` when the offset between the eyes of [m] runs mostly up and down, as when the lenses were stacked.
 *
 * Claude: epipolar lines run along the direction between the two viewpoints, whatever the scene's depth.
 */
private fun looksStacked(m: Matches): Boolean {
    val p1 = MatOfPoint2f(*m.left.toTypedArray()); val p2 = MatOfPoint2f(*m.right.toTypedArray())
    val f = Calib3d.findFundamentalMat(p1, p2, Calib3d.FM_RANSAC, 1.0, 0.99)
    val stacked = if (f == null || f.rows() != 3) false else {
        val lines = Mat()
        Calib3d.computeCorrespondEpilines(p1, 1, f, lines)
        // Claude: line ax + by + c = 0 runs along (b, -a), so it is closer to vertical when |a| > |b|
        val vertical = (0 until lines.rows()).count { val l = lines.get(it, 0); abs(l[0]) > abs(l[1]) }
        Log.d(TAG, "Epipolar lines: $vertical of ${lines.rows()} closer to vertical")
        lines.release(); f.release()
        vertical > 0.7 * m.left.size
    }
    p1.release(); p2.release()
    return stacked
}

/** Homographies that rectify the left ([h1]) and right ([h2]) eye, and the inliers' remaining x offsets. */
private class Rectification(val h1: Mat, val h2: Mat, val disparities: List<Double>)

/**
 * Returns homographies that put every matched point of [m] on the same row in both eyes, or `null` when the
 * stereo geometry can't be estimated or the warps would distort the images too much.
 */
private fun rectify(m: Matches, size: Size): Rectification? {
    val mats = mutableListOf<Mat>()
    fun <T : Mat> track(mat: T): T = mat.also { mats += it }
    try {
        val p1 = track(MatOfPoint2f(*m.left.toTypedArray())); val p2 = track(MatOfPoint2f(*m.right.toTypedArray()))
        val mask = track(Mat())
        val f = Calib3d.findFundamentalMat(p1, p2, Calib3d.FM_RANSAC, 1.0, 0.99, mask)?.let(::track)
        if (f == null || f.rows() != 3) { Log.w(TAG, "No stereo geometry"); return null }
        val keep = (0 until mask.rows()).filter { mask.get(it, 0)[0] != 0.0 }
        if (keep.size < 30) { Log.w(TAG, "Only ${keep.size} stereo inliers"); return null }
        val in1 = track(MatOfPoint2f(*keep.map { m.left[it] }.toTypedArray()))
        val in2 = track(MatOfPoint2f(*keep.map { m.right[it] }.toTypedArray()))
        val h1 = track(Mat()); val h2 = track(Mat())
        if (!Calib3d.stereoRectifyUncalibrated(in1, in2, f, size, h1, h2, 3.0)) { Log.w(TAG, "Rectification failed"); return null }

        // Claude: rectification can wildly stretch an image when the geometry is weak; refuse big corner moves
        val diagonal = hypot(size.width, size.height)
        val corners = track(MatOfPoint2f(Point(0.0, 0.0), Point(size.width, 0.0), Point(0.0, size.height), Point(size.width, size.height)))
        for (h in listOf(h1, h2)) {
            val moved = track(MatOfPoint2f()); Core.perspectiveTransform(corners, moved, h)
            val worst = corners.toList().zip(moved.toList()).maxOf { (a, b) -> hypot(a.x - b.x, a.y - b.y) }
            if (worst > 0.15 * diagonal) { Log.w(TAG, "Rectification too distorting (${worst.toInt()} px)"); return null }
        }
        val r1 = track(MatOfPoint2f()); val r2 = track(MatOfPoint2f())
        Core.perspectiveTransform(in1, r1, h1); Core.perspectiveTransform(in2, r2, h2)
        val a = r1.toList(); val b = r2.toList()
        val rowError = a.indices.map { abs(a[it].y - b[it].y) }.sorted()[a.size / 2]
        Log.d(TAG, "Rectified: median row error ${"%.2f".format(rowError)} px over ${a.size} inliers")
        if (rowError > 2.0) return null
        return Rectification(h1.clone(), h2.clone(), a.indices.map { a[it].x - b[it].x })
    } finally {
        mats.forEach { it.release() }
    }
}

/** Returns the largest rectangle (shrunk from the mask's bounding box) in which [mask] is entirely non-zero. */
private fun largestInnerRect(mask: Mat): Rect {
    val points = MatOfPoint(); Core.findNonZero(mask, points)
    var r = Imgproc.boundingRect(points); points.release()
    // Claude: peel off whichever edge row or column has the most holes until none are left
    while (r.width > 16 && r.height > 16) {
        fun holes(x: Int, y: Int, w: Int, h: Int) = w * h - Core.countNonZero(mask.submat(Rect(x, y, w, h)))
        val top = holes(r.x, r.y, r.width, 1); val bottom = holes(r.x, r.y + r.height - 1, r.width, 1)
        val left = holes(r.x, r.y, 1, r.height); val right = holes(r.x + r.width - 1, r.y, 1, r.height)
        val worst = maxOf(top, bottom, left, right)
        if (worst == 0) break
        r = when (worst) {
            top -> Rect(r.x, r.y + 1, r.width, r.height - 1)
            bottom -> Rect(r.x, r.y, r.width, r.height - 1)
            left -> Rect(r.x + 1, r.y, r.width - 1, r.height)
            else -> Rect(r.x, r.y, r.width - 1, r.height)
        }
    }
    return r
}

/**
 * Returns the nearness (`CV_8U`, 255 = nearest) and validity mask (`CV_8U`) of the rectified eyes [l] and [r], at
 * up to 1024 px wide, searching the offsets that [disparities] (left x minus right x of matched points) span, or
 * `null` when there are too few to go on.
 */
private fun nearness(l: Mat, r: Mat, disparities: List<Double>): Pair<Mat, Mat>? {
    if (disparities.size < 20) return null
    val scale = minOf(1.0, 1024.0 / l.cols())
    val gl = Mat(); val gr = Mat()
    Imgproc.cvtColor(l, gl, Imgproc.COLOR_RGB2GRAY); Imgproc.cvtColor(r, gr, Imgproc.COLOR_RGB2GRAY)
    if (scale < 1.0) {
        Imgproc.resize(gl, gl, Size(), scale, scale, Imgproc.INTER_AREA)
        Imgproc.resize(gr, gr, Size(), scale, scale, Imgproc.INTER_AREA)
    }
    val sorted = disparities.map { it * scale }.sorted()
    val lo = floor(sorted[(sorted.size * 0.02).toInt()]).toInt() - 4
    val hi = ceil(sorted[(sorted.size * 0.98).toInt()]).toInt() + 4
    val range = (((hi - lo) + 15) / 16 * 16).coerceIn(16, 256)
    Log.d(TAG, "Depth search: disparity $lo..${lo + range} at ${gl.cols()} px")

    val block = 5
    val sgbm = org.opencv.calib3d.StereoSGBM.create(lo, range, block, 8 * block * block, 32 * block * block,
        1, 0, 10, 100, 2, org.opencv.calib3d.StereoSGBM.MODE_SGBM_3WAY)
    val disparity = Mat()
    sgbm.compute(gl, gr, disparity)
    gl.release(); gr.release()

    // Claude: unmatched pixels come back below the search range; they're left out of the scaling
    val valid = Mat()
    Core.compare(disparity, Scalar.all((lo * 16).toDouble()), valid, Core.CMP_GE)
    if (Core.countNonZero(valid) < 0.05 * valid.total()) { disparity.release(); valid.release(); return null }
    val mm = Core.minMaxLoc(disparity, valid)
    val scaled = Mat()
    disparity.convertTo(scaled, CvType.CV_8U, 255.0 / (mm.maxVal - mm.minVal).coerceAtLeast(1.0), -mm.minVal * 255.0 / (mm.maxVal - mm.minVal).coerceAtLeast(1.0))
    disparity.release()
    return scaled to valid
}

/** Returns [near] and [valid] from [nearness] as a colour depth map (RGB, near is warm, unknown black) of [size]. */
private fun depthColours(near: Mat, valid: Mat, size: Size): Mat {
    val colour = Mat()
    Imgproc.applyColorMap(near, colour, Imgproc.COLORMAP_TURBO)
    Imgproc.cvtColor(colour, colour, Imgproc.COLOR_BGR2RGB) // applyColorMap writes BGR
    val invalid = Mat(); Core.bitwise_not(valid, invalid)
    colour.setTo(Scalar.all(0.0), invalid)
    invalid.release()
    Imgproc.resize(colour, colour, size, 0.0, 0.0, Imgproc.INTER_NEAREST)
    return colour
}

/** Returns the left eye [l] with background blur from [near] and [valid] (see [nearness]), focused at [focus]. */
private fun portrait(l: Mat, near: Mat, valid: Mat, focus: Float, blur: Float): Mat {
    // Claude: portraitBlur wants 0 = near; nearness is 255 = near
    val depth = Mat(); near.convertTo(depth, CvType.CV_32F, -1.0 / 255, 1.0)
    val confidence = Mat(); valid.convertTo(confidence, CvType.CV_32F, 1.0 / 255)
    Imgproc.resize(depth, depth, l.size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
    Imgproc.resize(confidence, confidence, l.size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
    return portraitBlur(l, depth, confidence, focus.toDouble(), blur.toDouble()).also { depth.release(); confidence.release() }
}
