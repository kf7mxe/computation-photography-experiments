package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.FullscreenPage
import com.kf7mxe.prescent.GlobalNavigator
import com.kf7mxe.prescent.sphereParallaxStore
import com.lightningkite.kiteui.*
import com.lightningkite.kiteui.models.*
import com.lightningkite.kiteui.navigation.Page
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.reactive.context.reactive
import com.lightningkite.reactive.core.Constant
import com.lightningkite.reactive.core.Reactive
import com.lightningkite.reactive.core.Signal
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

class PhotoSpherePage(
    val frames: List<String> = listOf(),
    val orientations: List<SphereOrientation> = listOf()
) : Page, FullscreenPage {
    override val title: Reactive<String> get() = Constant("Photo Sphere")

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
                centered.expanding.text("No images to stitch.")
                return@col
            }

            processingFrame(
                title = "Photo Sphere",
                saving = isProcessing,
                canSave = { true },
                onSave = { processInternal(fullSize = true) },
                success = { if (saveSuccess()) "✓ Saved to gallery!" else null },
                error = error,
                original = { frames.first() },
                // Claude: no crop tools; the result is a 360° panorama that must stay whole
                snapshot = { sphereParallaxStore.value },
                restore = { sphereParallaxStore.value = it as Boolean },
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

                    // Claude: shown over an old preview too, so a re-run after a settings change is visible
                    shownWhen { isProcessing() || previewProcessing() }.frame {
                        atBottomCenter.activityIndicator()
                    }

                    shownWhen {
                        !isProcessing() && !previewProcessing() && previewPath() == null && resultPath() == null && error() == null
                    }.frame {
                        centered.text("Press \"Save\" to create the panorama")
                    }
                },
                settings = {
                    expanding.scrolling.col {
                        shownWhen { resultPath() != null }.button {
                            text("Open 360° viewer")
                            onClick { resultPath.value?.let { GlobalNavigator.main.navigate(SphereViewerPage(it)) } }
                        }

                        card.padded.col {
                            h2 { content = "Stitch Info" }
                            text { ::content { "${frames.size} frames to stitch" } }
                            row {
                                expanding.text("Correct close objects")
                                switch { checked bind sphereParallaxStore }
                            }
                            subtext("Bends each photo slightly at the seams so nearby furniture lines up. Leave off outdoors or for far scenes.")
                        }

                        // ── Input frame grid ──────────────────────────────────────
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

            // Auto-preview
            reactive {
                sphereParallaxStore()
                if (frames.size >= 2) {
                    // A settings change invalidates the saved full-size result shown above.
                    resultPath.value = null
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
            val result = processPhotoSphere(
                frames,
                orientations = orientations,
                maxPreviewSize = if (fullSize) 0 else 1024,
                parallaxCorrection = sphereParallaxStore.value
            )
            if (fullSize) {
                resultPath.value = result
                if (result != null) saveSuccess.value = true
                else error.value = "Processing failed — no result produced"
            } else {
                previewPath.value = result
                if (result == null) error.value = "Couldn't stitch these frames into a panorama"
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
