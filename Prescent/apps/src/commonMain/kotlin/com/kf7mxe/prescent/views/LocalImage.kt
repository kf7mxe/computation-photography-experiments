package com.kf7mxe.prescent.views

import com.lightningkite.kiteui.models.ImageSource

/** Returns an image source for [path], which is an absolute file path or a `content://` URI. */
expect fun localImage(path: String): ImageSource
