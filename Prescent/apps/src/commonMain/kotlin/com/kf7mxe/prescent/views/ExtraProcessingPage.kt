package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.FullscreenPage
import com.kf7mxe.prescent.GlobalNavigator
import com.kf7mxe.prescent.utils.fmt
import com.lightningkite.kiteui.*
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

/** Shows a live preview of [mode]'s processing of [paths] with its settings, and saves the full-size result. */
class ExtraProcessingPage(val mode: ExtraMode, val paths: List<String>) : Page, FullscreenPage {
    override val title: Reactive<String> get() = Constant(mode.label)

    private val align = Signal(true)
    private val lighten = Signal(false)
    private val docStyle = Signal("Color")
    private val magnifyAmount = Signal(20f)
    private val magnifyBand = Signal(0.8f to 3f)
    private val settingSignals = listOf(align, lighten, docStyle, magnifyAmount, magnifyBand)

    private val result = Signal<ExtraResult?>(null)
    private val frameIndex = Signal(0)
    private val previewing = Signal(false)
    private val saving = Signal(false)
    private val saved = Signal<String?>(null)
    private val error = Signal<String?>(null)
    private var previewJob: Job? = null

    private val magnifyBands = listOf(
        (0.2f to 0.8f) to "Breathing",
        (0.8f to 3f) to "Pulse",
        (3f to 12f) to "Vibration",
    )

    private fun settings() = ExtraSettings(
        align = align.value, lighten = lighten.value, docStyle = docStyle.value,
        magnifyAmount = magnifyAmount.value, magnifyBand = magnifyBand.value,
    )

    override fun ElementWriter.CanAddTheme.render() {
        col {
            processingFrame(
                title = mode.label,
                saving = saving,
                canSave = { result() != null },
                onSave = {
                    saving.value = true
                    error.value = null
                    try {
                        val full = processExtra(mode, paths, settings(), maxSize = 0)
                        saved.value = full?.path
                        // Claude: saving a magnified video rewrites the frames the preview was playing
                        if (full != null && full.frames.isNotEmpty()) result.value = full
                        if (full == null) error.value = "Saving failed"
                    } finally {
                        saving.value = false
                    }
                },
                success = { if (saved() != null) "✓ Saved to gallery!" else null },
                error = error,
                original = { paths.firstOrNull() },
                // Claude: Magnify saves a video, which the crop tools can't edit
                inputs = if (mode == ExtraMode.Magnify) emptyList() else paths,
                edited = { result()?.path },
                snapshot = { settingSignals.map { it.value } },
                restore = { restoreSignals(settingSignals, it) },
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
                        shownWhen { result()?.comparePath != null }.row {
                            sizedBox(SizeConstraints(width = 6.rem, height = 6.rem)).image {
                                scaleType = ImageScaleType.Fit
                                ::source { result()?.comparePath?.let(::localImage) }
                            }
                            centered.expanding.subtext("The page that was found")
                        }
                        when (mode) {
                            ExtraMode.LongExposure -> row {
                                toggleButton { text("Align frames"); checked bind align }
                                toggleButton { text("Light trails"); checked bind lighten }
                            }
                            ExtraMode.Document -> row {
                                listOf("Color", "Gray", "B&W").forEach { s ->
                                    toggleButton { text(s); checked bind docStyle.equalTo(s) }
                                }
                            }
                            ExtraMode.Magnify -> col {
                                row {
                                    magnifyBands.forEach { (band, name) ->
                                        toggleButton { text(name); checked bind magnifyBand.equalTo(band) }
                                    }
                                }
                                text { ::content { "Enlarge motion ${magnifyAmount().toInt()}×" } }
                                slider { range(5f, 60f, 5f); value.bind(magnifyAmount) }
                            }
                        }
                    }
                },
            )

            reactive {
                align(); lighten(); docStyle(); magnifyAmount(); magnifyBand()
                saved.value = null
                previewJob?.cancel()
                previewJob = launch {
                    delay(PREVIEW_DEBOUNCE_MS)
                    // Claude: a cancelled preview only stops at its next check; wait for it, so this run shows the newest settings
                    while (previewing.value) delay(100)
                    previewing.value = true
                    error.value = null
                    try {
                        val r = processExtra(mode, paths, settings(), maxSize = 1024)
                        if (r == null) error.value = "Processing failed" else result.value = r
                    } finally {
                        previewing.value = false
                    }
                }
            }

            if (mode == ExtraMode.Magnify) launch {
                // Claude: plays the magnified frames at roughly the speed they were recorded
                while (true) {
                    delay(33)
                    frameIndex.value += 1
                }
            }
        }
    }
}
