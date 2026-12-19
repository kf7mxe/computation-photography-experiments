package com.kf7mxe.prescent.views

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Parallax in degrees, and the lens movement that caused it along the frame's x (right), y (down) and viewing
 * axes, scaled to the parallax, or `null` when the direction is unclear. [focalScale] is the fitted focal
 * length over the nominal one.
 */
internal class ParallaxReading(val degrees: Float, val axis: FloatArray?, val focalScale: Float)

/**
 * Measures how far the lens has moved since earlier Photo Sphere shots, from the parallax that movement causes.
 *
 * Corners of the nearest earlier shot are placed in the live frame using the gyro, refined by optical flow, and
 * the best pure rotation between the two frames is fitted; whatever that rotation can't explain is parallax, which
 * the stitcher can't fix either. Not thread-safe: call everything from one thread.
 */
internal class ParallaxMeter {
    private class Reference(val gray: Mat, val axes: DoubleArray, val corners: List<Point>)

    private val references = mutableListOf<Reference>()

    /** Fitted focal length over the nominal one, smoothed over readings. */
    private var focalScale = 1.0

    /** How many shots back the reference of the last [measure] was, for logging. */
    var lastReferenceAge = 0
        private set

    /** Why the last [measure] returned `null`, for logging. */
    var lastFailure = ""
        private set

    fun clear() {
        references.forEach { it.gray.release() }
        references.clear()
        focalScale = 1.0
    }

    /**
     * Remembers the grayscale frame [gray] of a shot. [axes] are the frame's right, down and forward
     * directions in world coordinates (9 values, rows), matching the buffer's own x and y.
     */
    fun addReference(gray: Mat, axes: DoubleArray) {
        val corners = MatOfPoint()
        Imgproc.goodFeaturesToTrack(gray, corners, 400, 0.01, 10.0)
        references.add(Reference(gray.clone(), axes, corners.toList()))
        corners.release()
    }

    /**
     * Returns the parallax for the live frame [gray] with camera [axes], or `null` when no earlier shot
     * overlaps it or too few points track.
     */
    fun measure(gray: Mat, axes: DoubleArray, longSideFovDeg: Float): ParallaxReading? {
        // Claude: the gyro's heading wanders ~10° over a sphere, enough to throw the predicted corners out of
        // optical flow's reach, so prefer the newest overlapping shot over the closest one
        val ref = references.lastOrNull { dot(it.axes, 6, axes, 6) > OVERLAP_COS }
            ?: references.maxByOrNull { dot(it.axes, 6, axes, 6) } ?: return fail("no earlier shot")
        lastReferenceAge = references.size - 1 - references.indexOf(ref)
        val nominalF = (gray.cols() / 2.0) / tan(Math.toRadians(longSideFovDeg / 2.0))
        val cx = gray.cols() / 2.0; val cy = gray.rows() / 2.0
        val margin = 12.0
        val predictF = nominalF * focalScale

        // Claude: the gyro puts each corner within a few pixels of its spot, so tracking works even with little overlap
        val from = mutableListOf<Point>(); val guess = mutableListOf<Point>()
        for (p in ref.corners) {
            val w = toWorld(ref.axes, (p.x - cx) / predictF, (p.y - cy) / predictF)
            val z = dot(w, 0, axes, 6)
            if (z <= 0.1) continue
            val x = cx + predictF * dot(w, 0, axes, 0) / z; val y = cy + predictF * dot(w, 0, axes, 3) / z
            if (x < margin || y < margin || x > gray.cols() - margin || y > gray.rows() - margin) continue
            from.add(p); guess.add(Point(x, y))
        }
        if (from.size < 30) return fail("${from.size} corners overlap the earlier shot")

        val tracked = track(ref.gray, gray, from, guess)
        // Forward-backward check: a point that doesn't track back to where it started was lost
        val back = track(gray, ref.gray, tracked.map { it ?: Point() }, from)
        val curPx = mutableListOf<Point>(); val oldPx = mutableListOf<Point>()
        for (k in from.indices) {
            val t = tracked[k] ?: continue
            val b = back[k] ?: continue
            if (abs(b.x - from[k].x) > 1.0 || abs(b.y - from[k].y) > 1.0) continue
            curPx.add(t); oldPx.add(from[k])
        }
        if (curPx.size < 30) return fail("${curPx.size} of ${from.size} corners tracked")

        fun normalized(points: List<Point>, f: Double) = points.mapTo(mutableListOf()) { doubleArrayOf((it.x - cx) / f, (it.y - cy) / f) }
        fun medianResidual(f: Double): Double {
            val c = normalized(curPx, f); val o = normalized(oldPx, f)
            val r = fitRotation(c, o) ?: return Double.MAX_VALUE
            // Claude: compare in pixels; in normalized units a longer focal shrinks every residual and always wins
            return c.indices.map { k -> residual(r, c[k], o[k]).let { (it[0] * it[0] + it[1] * it[1]) * f * f } }.sorted()[c.size / 2]
        }
        // Claude: the real focal length runs several % off the spec sheet (the Pixel crops for distortion
        // correction), and a wrong one looks just like toward/away parallax, so keep fitting it
        val bestScale = (0..12).map { 0.94 + 0.02 * it }.minBy { medianResidual(nominalF * it) }
        focalScale = focalScale * 0.8 + bestScale * 0.2
        val f = nominalF * focalScale
        var cur = normalized(curPx, f); var old = normalized(oldPx, f)

        // Fit, drop points far beyond any parallax we'd show, fit again.
        var residuals = emptyList<DoubleArray>()
        repeat(2) {
            if (cur.size < 30) return fail("${cur.size} points fit one rotation")
            val r = fitRotation(cur, old) ?: return fail("rotation fit failed")
            residuals = cur.indices.map { k -> residual(r, cur[k], old[k]) }
            val keep = residuals.indices.filter { k -> sqrt(residuals[k][0] * residuals[k][0] + residuals[k][1] * residuals[k][1]) < MAX_RESIDUAL }
            cur = keep.mapTo(mutableListOf()) { cur[it] }; old = keep.mapTo(mutableListOf()) { old[it] }; residuals = keep.map { residuals[it] }
        }
        if (cur.size < 30) return fail("${cur.size} points fit one rotation")

        val size = Math.toDegrees(sqrt(residuals.sumOf { it[0] * it[0] + it[1] * it[1] } / residuals.size)).toFloat()
        val t = translationDirection(cur, residuals)?.let { t ->
            // Claude: the direction fit can't tell t from −t; nearer points shift more, never backwards, so the
            // residuals must point along (x·tz − tx, y·tz − ty), not against it
            val agreement = cur.indices.sumOf { k ->
                residuals[k][0] * (cur[k][0] * t[2] - t[0]) + residuals[k][1] * (cur[k][1] * t[2] - t[1])
            }
            if (agreement < 0) DoubleArray(3) { -t[it] } else t
        }
        return ParallaxReading(size, t?.let { FloatArray(3) { i -> size * it[i].toFloat() } }, focalScale.toFloat())
    }

    private fun fail(why: String): ParallaxReading? {
        lastFailure = why
        return null
    }

    private fun track(a: Mat, b: Mat, from: List<Point>, guess: List<Point>): List<Point?> {
        val prev = MatOfPoint2f(*from.toTypedArray())
        val next = MatOfPoint2f(*guess.toTypedArray())
        val status = MatOfByte(); val err = MatOfFloat()
        Video.calcOpticalFlowPyrLK(
            a, b, prev, next, status, err, Size(21.0, 21.0), 4,
            TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 30, 0.01), Video.OPTFLOW_USE_INITIAL_FLOW, 1e-4
        )
        val ok = status.toArray(); val pts = next.toArray()
        prev.release(); next.release(); status.release(); err.release()
        return pts.indices.map { if (ok[it].toInt() != 0) pts[it] else null }
    }

    private companion object {
        /** Residuals above this (radians, ~3°) are lost tracks rather than parallax. */
        const val MAX_RESIDUAL = 0.05

        /** Cosine of 40°: shots whose views point closer than this overlap well. */
        val OVERLAP_COS = kotlin.math.cos(Math.toRadians(40.0))

        fun dot(a: DoubleArray, ai: Int, b: DoubleArray, bi: Int) = a[ai] * b[bi] + a[ai + 1] * b[bi + 1] + a[ai + 2] * b[bi + 2]

        fun toWorld(axes: DoubleArray, x: Double, y: Double) = DoubleArray(3) { k -> axes[k] * x + axes[3 + k] * y + axes[6 + k] }

        fun ray(p: DoubleArray): DoubleArray {
            val n = sqrt(p[0] * p[0] + p[1] * p[1] + 1.0)
            return doubleArrayOf(p[0] / n, p[1] / n, 1.0 / n)
        }

        /** Returns the rotation (row-major 3×3) that best maps rays through [cur] onto rays through [old] (Kabsch). */
        fun fitRotation(cur: List<DoubleArray>, old: List<DoubleArray>): DoubleArray? {
            val h = DoubleArray(9)
            for (k in cur.indices) {
                val a = ray(cur[k]); val b = ray(old[k])
                for (r in 0..2) for (c in 0..2) h[r * 3 + c] += a[r] * b[c]
            }
            val hm = Mat(3, 3, CvType.CV_64F); hm.put(0, 0, *h)
            val w = Mat(); val u = Mat(); val vt = Mat()
            Core.SVDecomp(hm, w, u, vt)
            val uA = DoubleArray(9); val vtA = DoubleArray(9)
            u.get(0, 0, uA); vt.get(0, 0, vtA)
            hm.release(); w.release(); u.release(); vt.release()
            if (uA.any { it.isNaN() } || vtA.any { it.isNaN() }) return null
            // R = V·diag(1, 1, d)·Uᵀ with d making det(R) = +1
            fun rot(d: Double) = DoubleArray(9) { idx ->
                val r = idx / 3; val c = idx % 3
                vtA[r] * uA[c * 3] + vtA[3 + r] * uA[c * 3 + 1] + d * vtA[6 + r] * uA[c * 3 + 2]
            }
            val r = rot(1.0)
            return if (det(r) > 0) r else rot(-1.0)
        }

        fun det(m: DoubleArray) =
            m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6])

        /** Returns observed minus predicted normalised position of [cur], predicting it from [old] through rotation [r] (cur → old). */
        fun residual(r: DoubleArray, cur: DoubleArray, old: DoubleArray): DoubleArray {
            val o = ray(old)
            // Rᵀ·o maps the old ray back into the current camera
            val x = r[0] * o[0] + r[3] * o[1] + r[6] * o[2]
            val y = r[1] * o[0] + r[4] * o[1] + r[7] * o[2]
            val z = r[2] * o[0] + r[5] * o[1] + r[8] * o[2]
            return doubleArrayOf(cur[0] - x / z, cur[1] - y / z)
        }

        /**
         * Returns the unit lens movement (x, y, z), up to sign, that best explains the [residuals] at [points], or
         * `null` when no direction stands out (residuals that are mostly noise).
         *
         * Parallax shifts every point along the line toward the point the movement heads at, so each residual
         * is parallel to (x·tz − tx, y·tz − ty); the cross product being zero gives one linear equation in t.
         */
        fun translationDirection(points: List<DoubleArray>, residuals: List<DoubleArray>): DoubleArray? {
            val ata = DoubleArray(9)
            for (k in points.indices) {
                val (x, y) = points[k]; val (rx, ry) = residuals[k]
                val row = doubleArrayOf(ry, -rx, rx * y - ry * x)
                for (i in 0..2) for (j in 0..2) ata[i * 3 + j] += row[i] * row[j]
            }
            val m = Mat(3, 3, CvType.CV_64F); m.put(0, 0, *ata)
            val values = Mat(); val vectors = Mat()
            Core.eigen(m, values, vectors)
            val v = DoubleArray(9); vectors.get(0, 0, v)
            val lambda = DoubleArray(3); values.get(0, 0, lambda)
            m.release(); values.release(); vectors.release()
            // Claude: eigenvalues come largest first. Noise fits every direction about equally, and then the
            // weakly constrained viewing axis would always "win", so demand a clear gap.
            if (lambda[2] > 0.25 * lambda[1]) return null
            val t = v.copyOfRange(6, 9)
            return if (t.any { it.isNaN() }) null else t
        }
    }
}
