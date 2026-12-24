package com.kf7mxe.prescent.views

import android.util.Log
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import kotlin.math.atan2
import kotlin.math.hypot

private const val TAG = "DocumentScan"

/**
 * Returns the page in the photo `paths[0]` cut out, straightened and cleaned in [ExtraSettings.docStyle]:
 * "Color" whitens the paper and removes shadows, "Gray" does the same in grey, and "B&W" gives pure black ink on
 * white.
 *
 * When no page outline is found, the whole photo is cleaned.
 */
internal fun scanDocument(paths: List<String>, settings: ExtraSettings, maxSize: Int): ExtraResult? {
    val photo = loadUpright(paths[0], maxSize, 0) ?: return null
    val gray = Mat(); Imgproc.cvtColor(photo, gray, Imgproc.COLOR_RGB2GRAY)
    val corners = findPage(gray)
    gray.release()
    val page = if (corners == null) photo.clone() else {
        val (tl, tr, br, bl) = corners
        val w = maxOf(hypot(tr.x - tl.x, tr.y - tl.y), hypot(br.x - bl.x, br.y - bl.y))
        val h = maxOf(hypot(bl.x - tl.x, bl.y - tl.y), hypot(br.x - tr.x, br.y - tr.y))
        val transform = Imgproc.getPerspectiveTransform(
            MatOfPoint2f(tl, tr, br, bl),
            MatOfPoint2f(Point(0.0, 0.0), Point(w, 0.0), Point(w, h), Point(0.0, h)),
        )
        Mat().also { Imgproc.warpPerspective(photo, it, transform, Size(w, h), Imgproc.INTER_CUBIC); transform.release() }
    }
    val cleaned = clean(page, settings.docStyle)

    val compare = if (maxSize > 0) {
        val marked = photo.clone()
        if (corners != null) {
            Imgproc.polylines(marked, listOf(MatOfPoint(*corners.toTypedArray())), true, Scalar(40.0, 220.0, 90.0), maxOf(3, photo.cols() / 150))
        }
        cacheJpeg(marked, "doc_found").also { marked.release() }
    } else null
    val result = previewOrSave(cleaned, maxSize, "document", paths[0])
    photo.release(); page.release(); cleaned.release()
    return ExtraResult(result, comparePath = compare, note = if (corners == null) "No page outline found, so the whole photo was cleaned" else null)
}

/** Returns the corners of the page in the 8-bit grey [image] as top-left, top-right, bottom-right, bottom-left, or `null`. */
internal fun findPage(image: Mat): List<Point>? {
    val scale = minOf(1.0, 800.0 / maxOf(image.cols(), image.rows()))
    val gray = Mat(); Imgproc.resize(image, gray, Size(), scale, scale, Imgproc.INTER_AREA)
    Imgproc.GaussianBlur(gray, gray, Size(5.0, 5.0), 0.0)
    val edges = Mat(); Imgproc.Canny(gray, edges, 40.0, 120.0)
    Imgproc.dilate(edges, edges, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0)))
    val contours = mutableListOf<MatOfPoint>()
    Imgproc.findContours(edges, contours, Mat(), Imgproc.RETR_LIST, Imgproc.CHAIN_APPROX_SIMPLE)
    val minArea = 0.2 * gray.total()
    gray.release(); edges.release()

    var best: List<Point>? = null; var bestArea = minArea
    for (c in contours) {
        val c2f = MatOfPoint2f(*c.toArray())
        val approx = MatOfPoint2f()
        Imgproc.approxPolyDP(c2f, approx, 0.02 * Imgproc.arcLength(c2f, true), true)
        val pts = approx.toArray()
        if (pts.size == 4 && Imgproc.isContourConvex(MatOfPoint(*pts))) {
            val area = Imgproc.contourArea(approx)
            if (area > bestArea) { bestArea = area; best = pts.toList() }
        }
        c2f.release(); approx.release(); c.release()
    }
    val found = best ?: return null.also { Log.d(TAG, "No page outline found") }
    // Claude: going round the centre by angle (clockwise, as y points down) gives each corner once even for a
    // tilted page, which picking by x + y and x - y doesn't; then start from the top-left
    val full = found.map { Point(it.x / scale, it.y / scale) }
    val cx = full.sumOf { it.x } / 4; val cy = full.sumOf { it.y } / 4
    val clockwise = full.sortedBy { atan2(it.y - cy, it.x - cx) }
    val first = clockwise.indices.minBy { clockwise[it].x + clockwise[it].y }
    return List(4) { clockwise[(first + it) % 4] }.also { Log.d(TAG, "Page corners: $it") }
}

/** Returns [page] with the paper made white and even, in [style] ("Color", "Gray" or "B&W"). */
private fun clean(page: Mat, style: String): Mat {
    // Claude: closing removes the ink, leaving the paper with its shadows; dividing by it flattens them out
    val k = (maxOf(page.cols(), page.rows()) / 40) or 1
    val small = minOf(1.0, 1000.0 / maxOf(page.cols(), page.rows()))
    fun normalize(channel: Mat): Mat {
        val paper = Mat(); Imgproc.resize(channel, paper, Size(), small, small, Imgproc.INTER_AREA)
        val ks = ((k * small).toInt() or 1).coerceAtLeast(3)
        Imgproc.morphologyEx(paper, paper, Imgproc.MORPH_CLOSE, Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(ks.toDouble(), ks.toDouble())))
        Imgproc.medianBlur(paper, paper, ks.coerceAtMost(255) or 1)
        Imgproc.resize(paper, paper, channel.size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
        val out = Mat(); Core.divide(channel, paper, out, 255.0)
        paper.release()
        return out
    }
    if (style == "Color") {
        val channels = mutableListOf<Mat>(); Core.split(page, channels)
        val flat = channels.map(::normalize)
        val out = Mat(); Core.merge(flat, out)
        (channels + flat).forEach { it.release() }
        return out
    }
    val gray = Mat(); Imgproc.cvtColor(page, gray, Imgproc.COLOR_RGB2GRAY)
    val flat = normalize(gray); gray.release()
    if (style == "B&W") {
        val block = ((maxOf(page.cols(), page.rows()) / 50) or 1).coerceAtLeast(3)
        Imgproc.adaptiveThreshold(flat, flat, 255.0, Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C, Imgproc.THRESH_BINARY, block, 10.0)
    }
    val out = Mat(); Imgproc.cvtColor(flat, out, Imgproc.COLOR_GRAY2RGB)
    flat.release()
    return out
}
