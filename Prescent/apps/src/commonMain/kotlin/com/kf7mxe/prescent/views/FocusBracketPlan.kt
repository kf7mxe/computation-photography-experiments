package com.kf7mxe.prescent.views

/**
 * Depth-of-field summary for one focus setting.
 *
 * [farMeters] is [Double.POSITIVE_INFINITY] when the focus distance is at or beyond the hyperfocal distance.
 * [framesToInfinity] is how many frames, each focused so its near limit meets the previous frame's far limit,
 * are needed to cover everything from this focus distance's near limit to infinity.
 */
data class FocusBracketPlan(
    val hyperfocalMeters: Double,
    val nearMeters: Double,
    val farMeters: Double,
    val framesToInfinity: Int,
)

/**
 * Computes the [FocusBracketPlan] for a lens at [focalLengthMm] and [aperture] focused at [focusDistanceMeters].
 *
 * [circleOfConfusionMm] defaults to a typical phone sensor value; use 0.02 for APS-C and 0.03 for full frame.
 */
fun planFocusBracket(
    focalLengthMm: Float,
    aperture: Float,
    focusDistanceMeters: Float,
    circleOfConfusionMm: Double = 0.005,
): FocusBracketPlan {
    val hyperfocal = focalLengthMm.toDouble().let { it * it } / (aperture * circleOfConfusionMm) / 1000.0
    fun near(s: Double) = hyperfocal * s / (hyperfocal + s)
    fun far(s: Double) = if (s >= hyperfocal) Double.POSITIVE_INFINITY else hyperfocal * s / (hyperfocal - s)

    var focus = focusDistanceMeters.toDouble()
    var frames = 1
    while (far(focus) < Double.POSITIVE_INFINITY && frames < 40) {
        // The next frame's near limit is this frame's far limit.
        val nextNear = far(focus)
        focus = hyperfocal * nextNear / (hyperfocal - nextNear).coerceAtLeast(1e-9)
        frames++
    }
    return FocusBracketPlan(hyperfocal, near(focusDistanceMeters.toDouble()), far(focusDistanceMeters.toDouble()), frames)
}
