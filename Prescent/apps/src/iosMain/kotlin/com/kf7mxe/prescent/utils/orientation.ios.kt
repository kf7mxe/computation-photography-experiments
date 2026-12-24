package com.kf7mxe.prescent.utils

import com.lightningkite.reactive.core.Signal
import platform.Foundation.NSNotificationCenter
import platform.Foundation.NSOperationQueue
import platform.UIKit.UIDevice
import platform.UIKit.UIDeviceOrientation

private fun UIDeviceOrientation.degrees(): Int? = when (this) {
    UIDeviceOrientationPortrait -> 0
    UIDeviceOrientationLandscapeLeft -> 90
    UIDeviceOrientationPortraitUpsideDown -> 180
    UIDeviceOrientationLandscapeRight -> 270
    else -> null
}

private val rotation: Signal<Int> by lazy {
    val signal = Signal(UIDevice.currentDevice.orientation.degrees() ?: 0)
    NSNotificationCenter.defaultCenter.addObserverForName(
        name = UIDevice.orientationDidChangeNotification,
        `object` = null,
        queue = NSOperationQueue.mainQueue,
    ) { _ ->
        UIDevice.currentDevice.orientation.degrees()?.let { signal.value = it }
    }
    UIDevice.currentDevice.beginGeneratingDeviceOrientationNotifications()
    signal
}

actual fun deviceRotation(): Signal<Int> = rotation
