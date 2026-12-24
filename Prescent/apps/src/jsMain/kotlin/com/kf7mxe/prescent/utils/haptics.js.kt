package com.kf7mxe.prescent.utils

actual fun performHapticFeedback(intensity: HapticIntensity) {}

actual fun playShutterSound() = Unit
actual fun openAppSettings() = Unit
actual fun setNightVision(on: Boolean) {
    kotlinx.browser.document.body?.style?.setProperty("filter", if (on) "grayscale(1) sepia(1) saturate(8) hue-rotate(-50deg) brightness(0.7)" else "")
}
