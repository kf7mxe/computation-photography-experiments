package com.kf7mxe.prescent.views

/** The two eye panoramas of a stereo sphere; both are equirectangular with the same crop. */
data class Sphere3dResult(val leftPath: String, val rightPath: String)

/**
 * Builds left- and right-eye 360° panoramas from the frames a 3D sphere capture saved in [frameDir].
 *
 * Each eye takes a thin column [eyeAngleDeg] to one side of every frame's centre, so a larger angle gives
 * stronger depth. A positive [maxPreviewSize] makes a quick low-resolution preview that is not saved to the gallery.
 * Returns `null` when the frames can't be read.
 */
expect suspend fun processSphere3d(frameDir: String, eyeAngleDeg: Double, maxPreviewSize: Int): Sphere3dResult?

/** Returns the right-eye file of the 3D sphere whose left-eye file is [leftPath], or `null` for a normal sphere. */
fun rightEyePath(leftPath: String): String? =
    if (leftPath.substringAfterLast('/').startsWith("PANO3D_")) leftPath.removeSuffix(".jpg") + "_R.jpg" else null
