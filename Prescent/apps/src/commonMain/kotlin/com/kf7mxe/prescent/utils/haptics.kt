package com.kf7mxe.prescent.utils

enum class HapticIntensity { Light, Medium, Heavy }

expect fun performHapticFeedback(intensity: HapticIntensity = HapticIntensity.Light)

/** Plays the system camera shutter sound. */
expect fun playShutterSound()

/** Opens this app's page in the system settings, where the user can grant permissions they refused. */
expect fun openAppSettings()

/** Tints the whole screen dim red, which keeps eyes adapted to the dark, when [on] is `true`. */
expect fun setNightVision(on: Boolean)
