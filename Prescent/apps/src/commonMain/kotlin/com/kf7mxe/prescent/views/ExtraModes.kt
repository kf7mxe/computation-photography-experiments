package com.kf7mxe.prescent.views

import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.reactive.context.invoke
import com.lightningkite.reactive.core.Signal

/** Camera modes that capture with the normal camera and hand the files to [ExtraProcessingPage]. */
enum class ExtraMode(val key: String, val label: String, val hint: String) {
    LongExposure("longexp", "Long Exp", "Blurs moving water, crowds and traffic while still things stay sharp. Hold steady."),
    Document("doc", "Scan", "Fit the whole page in view; it is straightened and cleaned up."),
    Magnify("magnify", "Magnify", "Put the phone on a tripod: records 5 seconds and enlarges tiny motions like breathing or a pulse."),
}

/**
 * Holds the state of the [ExtraMode] capture modes, shared between the camera page and the camera.
 *
 * Incrementing [trigger] captures in the selected [mode]; the camera then calls [onCaptured] with the files.
 */
class ExtraCapture(val onCaptured: (ExtraMode, List<String>) -> Unit) {
    /** The selected mode, or `null` while another mode is selected. */
    val mode = Signal<ExtraMode?>(null)
    val trigger = Signal(0)
    /** What the camera is doing during a capture, or `null` when idle. */
    val status = Signal<String?>(null)
    val longExposureFrames = Signal(16f)
}

/** Shows the hint and settings of the selected extra mode, and progress while capturing. */
fun ElementWriter.CanAddTheme.extraPanel(extra: ExtraCapture) {
    overlayCard.padded.col {
        shownWhen { extra.mode() == ExtraMode.LongExposure }.col {
            text { ::content { "${extra.longExposureFrames().toInt()} frames" } }
            slider { range(8f, 32f, 4f); value.bind(extra.longExposureFrames) }
        }
        shownWhen { extra.status() != null }.row {
            activityIndicator()
            text { ::content { extra.status() ?: "" } }
        }
    }
}
