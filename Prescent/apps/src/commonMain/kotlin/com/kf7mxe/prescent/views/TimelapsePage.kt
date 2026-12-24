package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.FullscreenPage
import com.lightningkite.kiteui.models.*
import com.lightningkite.kiteui.navigation.Page
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.reactive.context.invoke
import com.lightningkite.reactive.context.reactive
import com.lightningkite.reactive.core.Constant
import com.lightningkite.reactive.core.Reactive
import com.lightningkite.reactive.core.Signal
import com.lightningkite.reactive.extensions.equalTo
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/** Plays a preview of the timelapse made from [frames] with its settings, and saves it as a video. */
class TimelapsePage(val frames: List<String>, val hyperlapse: Boolean) : Page, FullscreenPage {
    private val name = if (hyperlapse) "Hyperlapse" else "Timelapse"
    override val title: Reactive<String> get() = Constant(name)

    private val fps = Signal(30)
    private val deflicker = Signal(true)
    private val smoothing = Signal(15f)

    private val result = Signal<ExtraResult?>(null)
    private val frameIndex = Signal(0)
    private val previewing = Signal(false)
    private val saving = Signal(false)
    private val saved = Signal<String?>(null)
    private val error = Signal<String?>(null)
    private var previewJob: Job? = null

    private fun settings() = TimelapseSettings(
        fps = fps.value, deflicker = deflicker.value, stabilize = hyperlapse, smoothing = smoothing.value.toInt(),
    )

    override fun ElementWriter.CanAddTheme.render() {
        col {
            processingFrame(
                title = name,
                saving = saving,
                canSave = { result() != null },
                onSave = {
                    saving.value = true
                    error.value = null
                    try {
                        val full = processTimelapse(frames, settings(), maxSize = 0)
                        saved.value = full?.path
                        if (full == null) error.value = "Saving failed"
                    } finally {
                        saving.value = false
                    }
                },
                success = { if (saved() != null) "✓ Video saved to gallery!" else null },
                error = error,
                original = { frames.firstOrNull() },
                preview = {
                    image {
                        scaleType = ImageScaleType.Fit
                        ::source {
                            val r = result()
                            val path = if (r == null || r.frames.isEmpty()) r?.path else r.frames[frameIndex() % r.frames.size]
                            path?.let(::localImage)
                        }
                    }
                    centered.shownWhen { previewing() }.activityIndicator()
                    atBottomCenter.shownWhen { result()?.note != null }.card.padded.text { ::content { result()?.note ?: "" } }
                },
                settings = {
                    expanding.scrolling.col {
                        row {
                            listOf(24, 30).forEach { f -> toggleButton { text("$f fps"); checked bind fps.equalTo(f) } }
                            toggleButton { text("Deflicker"); checked bind deflicker }
                        }
                        if (hyperlapse) col {
                            text { ::content { "Stabilization ${smoothing().toInt()}" } }
                            slider { range(3f, 40f, 1f); value bind smoothing }
                        }
                    }
                },
            )

            reactive {
                fps(); deflicker(); smoothing()
                saved.value = null
                previewJob?.cancel()
                previewJob = launch {
                    delay(PREVIEW_DEBOUNCE_MS)
                    // Claude: a cancelled preview only stops at its next check; wait for it, so this run shows the newest settings
                    while (previewing.value) delay(100)
                    previewing.value = true
                    error.value = null
                    try {
                        val r = processTimelapse(frames, settings(), maxSize = 480)
                        if (r == null) error.value = "Processing failed" else result.value = r
                    } finally {
                        previewing.value = false
                    }
                }
            }

            launch {
                while (true) {
                    delay(1000L / fps.value)
                    frameIndex.value += 1
                }
            }
        }
    }
}
