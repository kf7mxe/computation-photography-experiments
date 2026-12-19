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
    val saveSuccess = Signal(false)
    val error = Signal<String?>(null)
    val rotation = Signal(0)

    private var previewJob: Job? = null

    override fun ElementWriter.CanAddTheme.render() {
        col {
            padded.row {
                button {
                    icon(Icon.arrowBack, "Back")
                    onClick { GlobalNavigator.main.goBack() }
                }
                centered.expanding.h2 { content = "Spatial / 3D" }
            }

            if (frames.size < 2) {
                centered.expanding.text("Need at least 2 images.")
                return@col
            }

            // ── Rotation control ──────────────────────────────────────────
            padded.row {
                text("Rotate:")
                listOf(0 to "0\u00b0", 90 to "90\u00b0", 180 to "180\u00b0", 270 to "270\u00b0").forEach { (deg, label) ->
                    toggleButton {
                        text(label); checked bind rotation.equalTo(deg)
                    }
                }
            }

            expanding.scrolling.col {
                // ── Source image pair ─────────────────────────────────────
                padded.scrolling.row {
                    frames.forEach { path ->
                        sizedBox(SizeConstraints(width = 10.rem, height = 20.rem)).image {
                            source = localImage(path)
                        }
                    }
                }

                // ── Results ───────────────────────────────────────────────
                card.padded.col {
                    h2 { content = "Side-by-Side" }
                    sizedBox(SizeConstraints(minHeight = 15.rem)).image {
                        reactive {
                            val path = sideBySidePath()
                            if (path != null) {
                                source = localImage(path)
                                visible = true
                            } else {
                                visible = false
                            }
                        }
                    }
                }

                card.padded.col {
                    h2 { content = "Depth Map" }
                    sizedBox(SizeConstraints(minHeight = 15.rem)).image {
                        reactive {
                            val path = depthMapPath()
                            if (path != null) {
                                source = localImage(path)
                                visible = true
                            } else {
                                visible = false
                            }
                        }
                    }
                }

                card.padded.col {
                    h2 { content = "Red-Cyan Anaglyph" }
                    sizedBox(SizeConstraints(minHeight = 15.rem)).image {
                        reactive {
                            val path = anaglyphPath()
                            if (path != null) {
                                source = localImage(path)
                                visible = true
                            } else {
                                visible = false
                            }
                        }
                    }
                }

                // ── Save Success ──────────────────────────────────────────
                shownWhen { saveSuccess() }.frame {
                    centered.card.padded.text("\u2713 Saved to gallery!")
                }

                // ── Error ────────────────────────────────────────────────
                shownWhen { error() != null }.frame {
                    centered.card.padded.text { ::content { error() ?: "" } }
                }

                // ── Process Button ────────────────────────────────────────
                padded.important.button {
                    text { ::content { if (isProcessing()) "Processing..." else "Process Full" } }
                    ::enabled { !isProcessing() }
                    onClick { processInternal(fullSize = true) }
                }
            }

            // Auto-preview whenever rotation changes
            reactive {
                rotation()
                // A settings change invalidates the saved full-size result banner.
                saveSuccess.value = false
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
            val result = processSpatial(
                frames,
                maxPreviewSize = if (fullSize) 0 else 1024,
                rotation = rotation.value
            )
            if (result != null) {
                sideBySidePath.value = result.sideBySidePath
                depthMapPath.value = result.depthMapPath
                anaglyphPath.value = result.anaglyphPath
                if (fullSize) saveSuccess.value = true
            } else if (fullSize) {
                error.value = "Processing failed — no result produced"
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
