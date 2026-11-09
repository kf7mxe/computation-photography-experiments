package com.kf7mxe.prescent.utils

import com.lightningkite.reactive.core.Signal
import platform.Foundation.NSNotificationCenter
import platform.Foundation.NSOperationQueue
import platform.UIKit.UIDevice
import platform.UIKit.UIDeviceOrientation

private fun UIDeviceOrientation.toDisplayOrientation(): DisplayOrientation? = when (this) {
    UIDeviceOrientationPortrait, UIDeviceOrientationPortraitUpsideDown -> DisplayOrientation.Portrait
    UIDeviceOrientationLandscapeLeft, UIDeviceOrientationLandscapeRight -> DisplayOrientation.Landscape
    else -> null
}

private val _displayOrientation: Signal<DisplayOrientation> by lazy {
    val initial = UIDevice.currentDevice.orientation.toDisplayOrientation() ?: DisplayOrientation.Portrait
    val signal = Signal(initial)
    NSNotificationCenter.defaultCenter.addObserverForName(
        name = UIDevice.orientationDidChangeNotification,
        `object` = null,
        queue = NSOperationQueue.mainQueue,
    ) { _ ->
        UIDevice.currentDevice.orientation.toDisplayOrientation()?.let { signal.value = it }
    }
    UIDevice.currentDevice.beginGeneratingDeviceOrientationNotifications()
    signal
}

actual fun displayOrientation(): Signal<DisplayOrientation> = _displayOrientation
