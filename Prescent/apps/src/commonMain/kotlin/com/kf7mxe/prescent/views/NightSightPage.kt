package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.FullscreenPage
import com.kf7mxe.prescent.GlobalNavigator
import com.kf7mxe.prescent.utils.copyFileReferencesToPaths
import com.kf7mxe.prescent.utils.fmt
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

class NightSightPage(val frames: List<String> = listOf()) : Page, FullscreenPage {
    override val title: Reactive<String> get() = Constant("Night Sight")

    val nsAlgorithm = Signal(NightSightAlgorithm.AVERAGE)
    val useLucky = Signal(false)
    val luckyFraction = Signal(0.6f)
    val starTrail = Signal(false)
    val brightnessBoost = Signal(1.5f)
    val useDarkFrame = Signal(false)
    val darkFramePath = Signal<String?>(null)
    val isProcessing = Signal(false)
    val previewProcessing = Signal(false)
    val previewPath = Signal<String?>(null)
    val resultPath = Signal<String?>(null)
    val saveSuccess = Signal(false)
    val error = Signal<String?>(null)

    private var previewJob: Job? = null

    override fun ElementWriter.CanAddTheme.render() {
        col {
            padded.row {
                button {
                    icon(Icon.arrowBack, "Back")
                    onClick { GlobalNavigator.main.goBack() }
                }
                centered.expanding.h2 { content = "Night Sight" }
            }

            if (frames.isEmpty()) {
                centered.expanding.text("No frames captured. Go back and capture in Night mode.")
                return@col
            }

            expanding.scrolling.col {
                // ── Input frame strip ─────────────────────────────────────
                padded.scrolling.row {
                    frames.forEach { path ->
                        sizedBox(SizeConstraints(width = 4.rem, height = 4.rem)).image {
                            source = localImage(path)
                        }
                    }
                }

                // ── Algorithm Selection ──────────────────────────────────
                card.padded.col {
                    h2 { content = "Algorithm" }
                    scrolling.row {
                        NightSightAlgorithm.entries.forEach { algo ->
                            toggleButton {
                                text(algo.label)
                                checked bind nsAlgorithm.equalTo(algo)
                            }
                        }
                    }
                    text { ::content { nsAlgorithm().description } }
                }

                // ── Lucky Pre-filter ─────────────────────────────────────
                shownWhen { nsAlgorithm().supportsLuckyPreFilter }.card.padded.col {
                    h2 { content = "Combine: Lucky Frame Selection" }
                    text("Selects sharpest frames before stacking — removes motion blur")
                    row {
                        text("Enable")
                        switch { checked bind useLucky }
                    }
                    shownWhen { useLucky() }.col {
                        text { ::content { "Keep sharpest ${(luckyFraction() * 100).toInt()}% of frames" } }
                        slider { range(0.2f, 1.0f, 0.05f); value.bind(luckyFraction) }
                    }
                }
                reactive {
                    if (!nsAlgorithm().supportsLuckyPreFilter) useLucky.value = false
                }

                // ── Dark Frame Subtraction ──────────────────────────────
                card.padded.col {
                    h2 { content = "Dark Frame" }
                    subtext("Dark frame subtraction removes fixed-pattern noise from long exposures")
                    row {
                        text("Enable")
                        switch { checked bind useDarkFrame }
                    }
                    shownWhen { useDarkFrame() }.col {
                        row {
                            expanding.button {
                                icon(Icon.upload, "Select Dark Frame")
                                onClick {
                                    launch {
                                        val files = context.requestFiles(listOf("image/*"))
                                        if (files.isNotEmpty()) {
                                            val paths = copyFileReferencesToPaths(files)
                                            if (paths.isNotEmpty()) {
                                                darkFramePath.value = paths.first()
                                            }
                                        }
                                    }
                                }
                            }
                            button {
                                icon(Icon.close, "Clear")
                                onClick { darkFramePath.value = null; useDarkFrame.value = false }
                            }
                        }
                        text {
                            ::content {
                                darkFramePath()?.let { "Dark frame: $it" }
                                    ?: "No dark frame selected. Capture a photo with the lens covered and select it here."
                            }
                        }
                    }
                }

                // ── Stack Settings ──────────────────────────────────────
                card.padded.col {
                    h2 { content = "Stack Settings" }

                    col {
                        text { ::content { "Brightness Boost: ${brightnessBoost().fmt()}x" } }
                        slider { range(0.5f, 4.0f, 0.25f); value.bind(brightnessBoost) }
                    }

                    shownWhen { nsAlgorithm() == NightSightAlgorithm.AVERAGE }.row {
                        text("Star Trail Mode")
                        switch { checked bind starTrail }
                    }
                    reactive {
                        if (nsAlgorithm() != NightSightAlgorithm.AVERAGE) starTrail.value = false
                    }
                }

                // ── Preview & Result ──────────────────────────────────────
                sizedBox(SizeConstraints(minHeight = 25.rem)).frame {
                    image {
                        reactive {
                            val full = resultPath()
                            val prev = previewPath()
                            when {
                                full != null -> {
                                    source = localImage(full)
                                    visible = true; opacity = 1.0
                                }
                                prev != null -> {
                                    source = localImage(prev)
                                    visible = true; opacity = 0.7
                                }
                                else -> visible = false
                            }
                        }
                    }

                    shownWhen {
                        (isProcessing() || previewProcessing()) && previewPath() == null
                    }.frame {
                        atBottomCenter.activityIndicator()
                    }

                    shownWhen {
                        !isProcessing() && !previewProcessing() && previewPath() == null && resultPath() == null
                    }.frame {
                        centered.text("Adjust settings for preview")
                    }

                    shownWhen {
                        (isProcessing() || previewProcessing()) && previewPath() != null
                    }.frame {
                        atCenterEnd.padded.text("Updating...")
                    }
                }

                // ── Error ────────────────────────────────────────────────
                shownWhen { error() != null }.frame {
                    centered.card.padded.text { ::content { error() ?: "" } }
                }

                // ── Save Success ──────────────────────────────────────────
                shownWhen { saveSuccess() }.frame {
                    centered.card.padded.text("✓ Saved to gallery!")
                }

                // ── Process Full Button ───────────────────────────────────
                padded.important.button {
                    text { ::content { if (isProcessing()) "Processing..." else "Process Full Image" } }
                    ::enabled { !isProcessing() }
                    onClick { processInternal(fullSize = true) }
                }
            }

            // Auto-preview on settings change
            reactive {
                nsAlgorithm()
                useLucky()
                luckyFraction()
                starTrail()
                brightnessBoost()
                useDarkFrame()
                darkFramePath()

                // A settings change invalidates the saved full-size result shown above.
                resultPath.value = null
                previewJob?.cancel()
                previewJob = launch {
                    delay(PREVIEW_DEBOUNCE_MS)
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
            val result = processNightSight(
                frames,
                algorithm = nsAlgorithm.value,
                useLuckyPreFilter = useLucky.value && nsAlgorithm.value.supportsLuckyPreFilter,
                luckyKeepFraction = luckyFraction.value,
                starTrail = starTrail.value,
                darkFramePath = if (useDarkFrame.value) darkFramePath.value else null,
                brightnessBoost = brightnessBoost.value,
                maxPreviewSize = if (fullSize) 0 else 1024
            )
            if (fullSize) {
                resultPath.value = result
                if (result != null) saveSuccess.value = true
                else error.value = "Processing failed — no result produced"
            } else {
                previewPath.value = result
            }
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
