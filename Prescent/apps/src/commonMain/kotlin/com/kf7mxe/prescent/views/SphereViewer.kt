package com.kf7mxe.prescent.views

import com.lightningkite.kiteui.views.ElementWriter
import com.lightningkite.reactive.core.Reactive

/**
 * Shows the equirectangular panorama at [path] as an interactive 360° view: drag to look around, pinch to zoom.
 *
 * When [rightEye] holds a path, [path] is the left eye and the view is a red-cyan anaglyph of the pair.
 */
expect fun ElementWriter.sphereViewer(path: Reactive<String?>, rightEye: Reactive<String?>)
