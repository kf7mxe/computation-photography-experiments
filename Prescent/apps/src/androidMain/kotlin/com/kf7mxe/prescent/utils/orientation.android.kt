package com.kf7mxe.prescent.utils

import android.content.ComponentCallbacks
import android.content.res.Configuration
import com.lightningkite.kiteui.views.AndroidAppContext
import com.lightningkite.reactive.core.Signal

private val _displayOrientation: Signal<DisplayOrientation> by lazy {
    val ctx = AndroidAppContext.applicationCtx
    val initial = when (ctx.resources.configuration.orientation) {
        Configuration.ORIENTATION_LANDSCAPE -> DisplayOrientation.Landscape
        else -> DisplayOrientation.Portrait
    }
    val signal = Signal(initial)
    ctx.registerComponentCallbacks(object : ComponentCallbacks {
        override fun onConfigurationChanged(newConfig: Configuration) {
            signal.value = when (newConfig.orientation) {
                Configuration.ORIENTATION_LANDSCAPE -> DisplayOrientation.Landscape
                else -> DisplayOrientation.Portrait
            }
        }
        override fun onLowMemory() {}
    })
    signal
}

actual fun displayOrientation(): Signal<DisplayOrientation> = _displayOrientation
