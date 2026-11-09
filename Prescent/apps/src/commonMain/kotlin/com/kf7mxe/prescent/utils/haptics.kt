package com.kf7mxe.prescent.utils

enum class HapticIntensity { Light, Medium, Heavy }

expect fun performHapticFeedback(intensity: HapticIntensity = HapticIntensity.Light)
