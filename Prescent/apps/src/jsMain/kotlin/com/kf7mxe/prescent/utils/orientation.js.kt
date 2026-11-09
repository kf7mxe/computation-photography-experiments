package com.kf7mxe.prescent.utils

import com.lightningkite.reactive.core.Signal
import kotlinx.browser.window
import org.w3c.dom.MediaQueryList
import org.w3c.dom.MediaQueryListEvent
import org.w3c.dom.events.EventListener

private val _displayOrientation: Signal<DisplayOrientation> by lazy {
    val mql: MediaQueryList = window.matchMedia("(orientation: portrait)")
    val initial = if (mql.matches) DisplayOrientation.Portrait else DisplayOrientation.Landscape
    val signal = Signal(initial)
    mql.addEventListener("change", EventListener { event ->
        val mqlEvent = event.unsafeCast<MediaQueryListEvent>()
        signal.value = if (mqlEvent.matches) DisplayOrientation.Portrait else DisplayOrientation.Landscape
    })
    signal
}

actual fun displayOrientation(): Signal<DisplayOrientation> = _displayOrientation
