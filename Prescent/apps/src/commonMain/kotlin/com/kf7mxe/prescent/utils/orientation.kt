package com.kf7mxe.prescent.utils

import com.lightningkite.reactive.core.Signal

/**
 * Returns how far the device is physically turned from upright, as `0`, `90`, `180` or `270` degrees.
 *
 * The value matches the display rotation the system would pick if the screen were free to rotate
 * (`90` is the phone turned anticlockwise, its top to the left). It keeps changing while the screen
 * itself is locked to portrait, so the camera can rotate its icons and photos instead of its layout.
 */
expect fun deviceRotation(): Signal<Int>
