package com.kf7mxe.prescent.views

import com.lightningkite.reactive.core.Signal

/**
 * The camera mode a shortcut, the Quick Settings tile or another app asked to open in, or `null`.
 *
 * Values are the camera's mode keys: `hdr`, `single`, `night`, `astro`, `startrail`, `composite`, `focus`,
 * `spatial`, `sphere`, `sphere3d`, `longexp`, `magnify`, `timelapse`, plus `scan` (Photo mode, ready to scan a page).
 * The camera switches to it and sets it back to `null`.
 */
val launchMode = Signal<String?>(null)

/** Whether the screen in front was opened by another app asking for a photo (Android's image-capture request); the camera returns its next photo. */
val captureRequested = Signal(false)

/** Hands the finished photo at [path] back to the app that asked for it, and closes the camera. */
expect fun deliverCapturedPhoto(path: String)
