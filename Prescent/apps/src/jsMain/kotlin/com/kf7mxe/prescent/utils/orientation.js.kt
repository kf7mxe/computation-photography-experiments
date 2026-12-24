package com.kf7mxe.prescent.utils

import com.lightningkite.reactive.core.Signal

// Claude: a browser rotates the page itself, so the icons never need to turn
private val rotation = Signal(0)

actual fun deviceRotation(): Signal<Int> = rotation
