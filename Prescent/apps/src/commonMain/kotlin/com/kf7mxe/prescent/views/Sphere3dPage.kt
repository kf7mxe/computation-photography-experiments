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
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

class Sphere3dPage(val frameDir: String) : Page, FullscreenPage {
    override val title: Reactive<String> get() = Constant("3D Sphere")

    val eyeAngle = Signal(4f)
    val isProcessing = Signal(false)
    val previewProcessing = Signal(false)
    val previewPath = Signal<String?>(null)
    val resultPath = Signal<String?>(null)
    val error = Signal<String?>(null)

    private var previewJob: Job? = null

    override fun ElementWriter.CanAddTheme.render() {
        col {
            processingFrame(
                title = "3D Sphere",
                saving = isProcessing,
                canSave = { true },
                onSave = { process(fullSize = true) },
                success = {
                    if (resultPath() != null) "✓ Saved to gallery, plus a top-bottom copy for VR apps in Pictures/Prescent/PhotoSphere3D"
                    else null
                },
                error = error,
                original = { null },
                // Claude: no crop tools; the result is a 360° panorama that must stay whole
                snapshot = { eyeAngle.value },
                restore = { eyeAngle.value = it as Float },
                preview = {
                    image {
                        reactive {
                            val path = resultPath() ?: previewPath()
                            visible = path != null
                            if (path != null) source = localImage(path)
                        }
                    }
                    shownWhen { previewProcessing() || isProcessing() }.frame {
                        atBottomCenter.activityIndicator()
                    }
                },
                settings = {
                    expanding.scrolling.col {
                        shownWhen { (resultPath() ?: previewPath()) != null }.button {
                            text("Open 3D viewer")
                            onClick { (resultPath.value ?: previewPath.value)?.let { GlobalNavigator.main.navigate(SphereViewerPage(it)) } }
                        }

                        card.padded.col {
                            text { ::content { "3D strength: ${eyeAngle().toInt()}°" } }
                            slider { range(1f, 10f, 1f); value.bind(eyeAngle) }
                            text("Higher makes near things pop out more, but can be hard on the eyes up close.")
                        }
                    }
                },
            )

            reactive {
                eyeAngle()
                resultPath.value = null
                previewJob?.cancel()
                previewJob = launch {
                    delay(PREVIEW_DEBOUNCE_MS)
                    // Claude: a cancelled preview only stops at its next check; wait for it, so this run shows the newest settings
                    while (previewProcessing.value) delay(100)
                    process(fullSize = false)
                }
            }
        }
    }

    private suspend fun process(fullSize: Boolean) {
        val active = if (fullSize) isProcessing else previewProcessing
        if (active.value) return
        active.value = true
        error.value = null
        if (fullSize) previewJob?.cancel()
        try {
            val result = processSphere3d(frameDir, eyeAngle.value.toDouble(), if (fullSize) 0 else 2048)
            if (result == null) error.value = "Couldn't build a 3D sphere — turn a full circle slowly and try again"
            else if (fullSize) resultPath.value = result.leftPath
            else previewPath.value = result.leftPath
        } finally {
            active.value = false
        }
    }
}
