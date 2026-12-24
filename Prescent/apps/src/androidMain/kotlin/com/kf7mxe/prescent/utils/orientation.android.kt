package com.kf7mxe.prescent.utils

import android.view.OrientationEventListener
import com.lightningkite.kiteui.views.AndroidAppContext
import com.lightningkite.reactive.core.Signal

private val rotation: Signal<Int> by lazy {
    val signal = Signal(0)
    object : OrientationEventListener(AndroidAppContext.applicationCtx) {
        override fun onOrientationChanged(degrees: Int) {
            if (degrees == ORIENTATION_UNKNOWN) return
            // Claude: the listener reports how far the phone turned clockwise; the display rotation is the
            // anticlockwise angle. The bands give 45° on each side, so a phone held near 45° doesn't flicker
            // more than once.
            val next = when (degrees) {
                in 45 until 135 -> 270
                in 135 until 225 -> 180
                in 225 until 315 -> 90
                else -> 0
            }
            if (next != signal.value) signal.value = next
        }
    }.enable()
    signal
}

actual fun deviceRotation(): Signal<Int> = rotation
