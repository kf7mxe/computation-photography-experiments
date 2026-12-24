package com.kf7mxe.prescent.views

import com.lightningkite.kiteui.models.*
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.reactive.context.invoke
import com.lightningkite.reactive.core.Signal
import com.lightningkite.reactive.extensions.equalTo

/**
 * Holds the state of the Timelapse mode, shared between the camera page and the camera.
 *
 * Setting [running] to `true` starts taking a frame every [intervalSeconds] (every half second for a
 * [hyperlapse]); setting it back to `false` stops, and the camera calls [onCaptured] with the frames.
 */
class TimelapseCapture(val onCaptured: (frames: List<String>, hyperlapse: Boolean) -> Unit) {
    /** Whether Timelapse mode is selected. */
    val active = Signal(false)
    /** Whether the frames are for a handheld, walking hyperlapse rather than a tripod timelapse. */
    val hyperlapse = Signal(false)
    val intervalSeconds = Signal(2)
    val running = Signal(false)
    /** Frames taken so far. Set by the camera. */
    val frameCount = Signal(0)
    /** Seconds since the capture started. Set by the camera. */
    val elapsedSeconds = Signal(0)
}

/** Shows the timelapse interval choice, and the running time, frame count and resulting clip length. */
fun ElementWriter.CanAddTheme.timelapsePanel(timelapse: TimelapseCapture) {
    overlayCard.padded.col {
        shownWhen { !timelapse.hyperlapse() && !timelapse.running() }.row {
            listOf(1, 2, 5, 10).forEach { seconds ->
                toggleButton { text("${seconds}s"); checked bind timelapse.intervalSeconds.equalTo(seconds) }
            }
        }
        shownWhen { timelapse.hyperlapse() && !timelapse.running() }.text("A frame every ½ s · walk steadily")
        shownWhen { timelapse.running() }.col {
            text {
                ::content {
                    val s = timelapse.elapsedSeconds()
                    "● ${s / 60}:${(s % 60).toString().padStart(2, '0')} · ${timelapse.frameCount()} frames"
                }
            }
            subtext { ::content { "≈ ${timelapse.frameCount() / 30} s clip at 30 fps" } }
        }
    }
}

/** Settings of [processTimelapse]. */
data class TimelapseSettings(
    val fps: Int = 30,
    /** Whether brightness flicker between frames is evened out. */
    val deflicker: Boolean = true,
    /** Whether shake is smoothed out, for hyperlapses. */
    val stabilize: Boolean = false,
    /** How many frames either side the camera path is averaged over when stabilizing. */
    val smoothing: Int = 15,
)

/**
 * Turns the timelapse [frames] into a clip. With [maxSize] positive, returns small preview frames in
 * [ExtraResult.frames]; with `0`, encodes a full-size MP4, saves it to the gallery and returns its path.
 * Returns `null` on failure.
 */
expect suspend fun processTimelapse(frames: List<String>, settings: TimelapseSettings, maxSize: Int): ExtraResult?
