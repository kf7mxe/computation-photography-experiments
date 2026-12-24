package com.kf7mxe.prescent.views

/** Settings of [processExtra]; each [ExtraMode] reads only its own. */
data class ExtraSettings(
    /** Long exposure: whether frames are aligned first, for handheld bursts. */
    val align: Boolean = true,
    /** Long exposure: whether the brightest value wins (light trails) instead of the average. */
    val lighten: Boolean = false,
    /** Document: "Color", "Gray" or "B&W". */
    val docStyle: String = "Color",
    /** Motion magnification: how many times motion is enlarged. */
    val magnifyAmount: Float = 20f,
    /** Motion magnification: the frequency band, in hertz, of the motion to enlarge. */
    val magnifyBand: Pair<Float, Float> = 0.8f to 3f,
)

/**
 * The output of [processExtra].
 *
 * @property path the result image, or the first frame of a magnified video.
 * @property comparePath an image to show next to it: the photo with the detected page outlined.
 * @property frames the frames of a magnified video, in order; empty for still results.
 * @property note something the user should know about this result, or `null`.
 */
data class ExtraResult(
    val path: String?,
    val comparePath: String? = null,
    val frames: List<String> = emptyList(),
    val note: String? = null,
)

/**
 * Processes the files [paths] captured in [mode], at up to [maxSize] pixels or, when it is `0`, at full size and
 * saved to the gallery. Returns `null` on failure.
 */
expect suspend fun processExtra(mode: ExtraMode, paths: List<String>, settings: ExtraSettings, maxSize: Int): ExtraResult?
