package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.FullscreenPage
import com.kf7mxe.prescent.GlobalNavigator
import com.lightningkite.kiteui.models.*
import com.lightningkite.kiteui.navigation.Page
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.reactive.core.Constant
import com.lightningkite.reactive.core.Reactive
import com.lightningkite.reactive.core.Signal
import com.lightningkite.reactive.core.remember

/** Shows the photo sphere at [path] full screen in the interactive 360° viewer. */
class SphereViewerPage(val path: String) : Page, FullscreenPage {
    override val title: Reactive<String> get() = Constant("360° View")

    val anaglyph = Signal(true)

    override fun ElementWriter.CanAddTheme.render() {
        val rightEye = rightEyePath(path)
        col {
            padded.row {
                button {
                    icon(Icon.arrowBack, "Back")
                    onClick { GlobalNavigator.main.goBack() }
                }
                centered.expanding.col {
                    h2 { content = "360° View" }
                    subtext("Drag to look around, pinch to zoom")
                }
                if (rightEye != null) toggleButton { text("3D (red-cyan)"); checked bind anaglyph }
            }
            expanding.sphereViewer(Constant(path), remember { if (anaglyph()) rightEye else null })
        }
    }
}
