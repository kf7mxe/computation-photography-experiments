package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.FullscreenPage
import com.kf7mxe.prescent.GlobalNavigator
import com.kf7mxe.prescent.utils.copyFileReferencesToPaths
import com.kf7mxe.prescent.utils.fmt
import com.kf7mxe.prescent.utils.readTextFile
import com.kf7mxe.prescent.utils.writeTextFile
import com.kf7mxe.prescent.nightLooksStore
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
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

/** Night Sight's choices, as saved in a look or beside a saved set. */
@Serializable
data class NightLook(
    val algorithm: NightSightAlgorithm,
    val useLucky: Boolean,
    val luckyFraction: Float,
    val starTrail: Boolean,
    val brightnessBoost: Float,
)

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
            if (frames.isEmpty()) {
                padded.button {
                    icon(Icon.arrowBack, "Back")
                    onClick { GlobalNavigator.main.goBack() }
                }
                centered.expanding.text("No frames captured. Go back and capture in Night mode.")
                return@col
            }

            load {
                // Claude: a set saved before reopens with the settings it was saved with
                readTextFile(sidecarPath)?.let { json ->
                    try { applyLook(Json.decodeFromString(NightLook.serializer(), json)) } catch (e: Exception) { }
                }
            }

            processingFrame(
                title = "Night Sight",
                saving = isProcessing,
                canSave = { true },
                onSave = { processInternal(fullSize = true) },
                success = { if (saveSuccess()) "✓ Saved to gallery!" else null },
                error = error,
                original = { frames.first() },
                inputs = frames,
                edited = { resultPath() ?: previewPath() },
                snapshot = ::currentLook,
                restore = { applyLook(it as NightLook) },
                preview = {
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
                        centered.text("Adjust settings to preview")
                    }

                    shownWhen {
                        (isProcessing() || previewProcessing()) && previewPath() != null
                    }.frame {
                        atCenterEnd.padded.text("Updating…")
                    }
                },
                settings = {
                    looksRow(nightLooksStore, NightLook.serializer(), ::currentLook, ::applyLook)
                    expanding.scrolling.col {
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
                            subtext("For frames shot in this app, the gyroscope's record of how much each one shook decides; otherwise the image sharpness does")
                            row {
                                text("Enable")
                                switch { checked bind useLucky }
                            }
                            shownWhen { useLucky() }.col {
                                text { ::content { "Keep sharpest ${(luckyFraction() * 100).toInt()}% of frames" } }
                                slider { range(0.2f, 1.0f, 0.05f); value.bind(luckyFraction) }
                            }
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
                        }

                        // ── Input frame strip ─────────────────────────────────────
                        padded.scrolling.row {
                            frames.forEach { path ->
                                sizedBox(SizeConstraints(width = 4.rem, height = 4.rem)).image {
                                    source = localImage(path)
                                }
                            }
                        }
                    }
                },
            )

            reactive {
                if (!nsAlgorithm().supportsLuckyPreFilter) useLucky.value = false
            }
            reactive {
                if (nsAlgorithm() != NightSightAlgorithm.AVERAGE) starTrail.value = false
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
                    // Claude: a cancelled preview only stops at its next check; wait for it, so this run shows the newest settings
                    while (previewProcessing.value) delay(100)
                    processInternal(fullSize = false)
                }
            }
        }
    }

    private fun currentLook() = NightLook(nsAlgorithm.value, useLucky.value, luckyFraction.value, starTrail.value, brightnessBoost.value)

    private fun applyLook(look: NightLook) {
        nsAlgorithm.value = look.algorithm
        useLucky.value = look.useLucky
        luckyFraction.value = look.luckyFraction
        starTrail.value = look.starTrail
        brightnessBoost.value = look.brightnessBoost
    }

    /** Where this set's settings are saved, beside its frames, so reopening it picks up where Save left off. */
    private val sidecarPath get() = frames[0].substringBeforeLast('/') + "/prescent-night.json"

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
                if (result != null) {
                    saveSuccess.value = true
                    writeTextFile(sidecarPath, Json.encodeToString(NightLook.serializer(), currentLook()))
                }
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
