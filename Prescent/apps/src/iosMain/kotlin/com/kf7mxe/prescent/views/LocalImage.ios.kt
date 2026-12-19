package com.kf7mxe.prescent.views

import com.lightningkite.kiteui.models.ImageRemote
import com.lightningkite.kiteui.models.ImageSource

actual fun localImage(path: String): ImageSource =
    ImageRemote(if (path.startsWith("/")) "file://$path" else path)
