package com.kf7mxe.prescent.views

import com.lightningkite.kiteui.views.ElementWriter
import com.lightningkite.kiteui.views.direct.text
import com.lightningkite.reactive.core.Reactive

actual fun ElementWriter.sphereViewer(path: Reactive<String?>, rightEye: Reactive<String?>) {
    text("360° viewer not available on this platform")
}
