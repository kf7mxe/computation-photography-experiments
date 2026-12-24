package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.FullscreenPage
import com.kf7mxe.prescent.GlobalNavigator
import com.lightningkite.kiteui.*
import com.lightningkite.kiteui.models.*
import com.lightningkite.kiteui.navigation.Page
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.reactive.context.reactive
import com.lightningkite.reactive.core.Constant
import com.lightningkite.reactive.core.Reactive
import com.lightningkite.reactive.core.Signal
import com.lightningkite.reactive.extensions.equalTo
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

class SpatialPage(val frames: List<String> = listOf()) : Page, FullscreenPage {
    override val title: Reactive<String> get() = Constant("Spatial / 3D")

    val isProcessing = Signal(false)
    val previewProcessing = Signal(false)
    val sideBySidePath = Signal<String?>(null)
    val depthMapPath = Signal<String?>(null)
    val anaglyphPath = Signal<String?>(null)
    val portraitPath = Signal<String?>(null)
    val portraitFocus = Signal(0.2f)
    val portraitBlur = Signal(0.5f)
    val saveSuccess = Signal(false)
    val error = Signal<String?>(null)
    val rotation = Signal(0)
    val swapEyes = Signal(false)
    val warning = Signal<String?>(null)
    private val shownResult = Signal("SBS")
    private val settingSignals = listOf(portraitFocus, portraitBlur, rotation, swapEyes)

    private var previewJob: Job? = null

    override fun ElementWriter.CanAddTheme.render() {
        col {
            if (frames.size < 2) {
                padded.button {
                    icon(Icon.arrowBack, "Back")
                    onClick { GlobalNavigator.main.goBack() }
                }
                centered.expanding.text("Need at least 2 images.")
                return@col
            }

            processingFrame(
                title = "Spatial / 3D",
                saving = isProcessing,
                canSave = { true },
                onSave = { processInternal(fullSize = true) },
                success = { if (saveSuccess()) "✓ Saved to gallery!" else null },
                error = error,
                original = { if (swapEyes()) frames.last() else frames.first() },
                // Claude: no crop tools; turning or cropping the side-by-side pair would break its stereo
                snapshot = { settingSignals.map { it.value } },
                restore = { restoreSignals(settingSignals, it) },
                preview = {
                    image {
                        scaleType = ImageScaleType.Fit
                        ::source {
                            val path = when (shownResult()) {
                                "Depth" -> depthMapPath()
                                "Portrait" -> portraitPath()
                                "Anaglyph" -> anaglyphPath()
                                else -> sideBySidePath()
                            }
                            path?.let(::localImage)
                        }
                    }
                    centered.shownWhen { isProcessing() || previewProcessing() }.activityIndicator()
                    atBottomCenter.padded.row {
                        listOf("SBS", "Depth", "Portrait", "Anaglyph").forEach { option ->
                            toggleButton { text(option); checked bind shownResult.equalTo(option) }
                        }
                    }
                },
                settings = {
                    expanding.scrolling.col {
                        shownWhen { warning() != null }.card.padded.text { ::content { warning() ?: "" } }

                        row {
                            toggleButton { text("Swap eyes"); checked bind swapEyes }
                            expanding.space()
                            menuButton {
                                icon(Icon.moreVert, "More")
                                opensMenu {
                                    padded.col {
                                        text("Rotate")
                                        row {
                                            listOf(0 to "0°", 90 to "90°", 180 to "180°", 270 to "270°").forEach { (deg, label) ->
                                                toggleButton { text(label); checked bind rotation.equalTo(deg) }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        shownWhen { shownResult() == "Portrait" }.col {
                            text { ::content { "Focus: ${(portraitFocus() * 100).toInt()}% (0 = nearest)" } }
                            slider { range(0f, 1f, 0.02f); value.bind(portraitFocus) }
                            text { ::content { "Background blur: ${(portraitBlur() * 100).toInt()}%" } }
                            slider { range(0f, 1f, 0.05f); value.bind(portraitBlur) }
                            subtext("Blur follows the depth the two lenses measured; areas without depth take that of their surroundings")
                        }

                        // ── Source image pair ─────────────────────────────────────
                        padded.row {
                            frames.forEach { path ->
                                sizedBox(SizeConstraints(width = 5.rem, height = 5.rem)).image {
                                    source = localImage(path)
                                }
                            }
                        }
                    }
                },
            )

            // Auto-preview whenever rotation changes
            reactive {
                rotation()
                swapEyes()
                portraitFocus()
                portraitBlur()
                // A settings change invalidates the saved full-size result banner.
                saveSuccess.value = false
                previewJob?.cancel()
                previewJob = launch {
                    delay(PREVIEW_DEBOUNCE_MS)
                    // Claude: a cancelled preview only stops at its next check; wait for it, so this run shows the newest settings
                    while (previewProcessing.value) delay(100)
                    processInternal(fullSize = false)
                }
            }
        }
    }

    private suspend fun processInternal(fullSize: Boolean) {
        val active = if (fullSize) isProcessing else previewProcessing
        if (active.value) return
        active.value = true
        error.value = null
        if (fullSize) {
            saveSuccess.value = false
            // A full-size run takes precedence over an in-flight preview.
            previewJob?.cancel()
        }

        try {
            val result = processSpatial(
                if (swapEyes.value) frames.reversed() else frames,
                maxPreviewSize = if (fullSize) 0 else 1024,
                rotation = rotation.value,
                portraitFocus = portraitFocus.value,
                portraitBlur = portraitBlur.value,
            )
            // Claude: a failed run clears the old images too, or they'd look like the result of the new settings
            sideBySidePath.value = result?.sideBySidePath
            depthMapPath.value = result?.depthMapPath
            anaglyphPath.value = result?.anaglyphPath
            portraitPath.value = result?.portraitPath
            warning.value = result?.warning
            if (result == null) error.value = "Processing failed — no result produced"
            else if (fullSize) saveSuccess.value = true
        } catch (e: kotlinx.coroutines.CancellationException) {
            throw e
        } catch (e: Exception) {
            e.printStackTrace()
            error.value = e.message ?: "Processing failed"
        } finally {
            active.value = false
        }
    }
}
