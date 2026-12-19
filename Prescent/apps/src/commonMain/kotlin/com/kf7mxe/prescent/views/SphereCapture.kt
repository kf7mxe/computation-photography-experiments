package com.kf7mxe.prescent.views

import com.lightningkite.reactive.core.Signal
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

data class SphereGhostFrame(val azimuth: Float, val pitch: Float, val path: String, val roll: Float = 0f)

/** Where the camera pointed for one frame; [roll] is the tilt around the viewing axis, positive when the right side is up. */
data class SphereOrientation(val azimuth: Float, val pitch: Float, val roll: Float = 0f)

/** A direction the user should photograph. [azimuth] and [pitch] are in degrees in the gyro's frame. */
data class SphereTarget(val azimuth: Float, val pitch: Float, val captured: Boolean = false)

/** Returns the angle in degrees between two view directions. */
fun angleBetween(az1: Float, pitch1: Float, az2: Float, pitch2: Float): Float {
    val a1 = az1 * PI / 180; val p1 = pitch1 * PI / 180
    val a2 = az2 * PI / 180; val p2 = pitch2 * PI / 180
    val dot = sin(a1) * cos(p1) * sin(a2) * cos(p2) + sin(p1) * sin(p2) + cos(a1) * cos(p1) * cos(a2) * cos(p2)
    return (acos(dot.coerceIn(-1.0, 1.0)) * 180 / PI).toFloat()
}

/** Wraps [degrees] into `-180..180`. */
fun wrapDegrees(degrees: Float): Float {
    var d = degrees % 360f
    if (d < -180f) d += 360f
    if (d > 180f) d -= 360f
    return d
}

/**
 * State and guidance for a Photo Sphere capture: which directions still need a photo
 * and where earlier photos were taken.
 */
class SphereCapture {
    val frames = Signal<List<String>>(listOf())
    /** Heading, pitch and roll of each frame in [frames], as the motion sensor measured them. */
    val orientations = mutableListOf<SphereOrientation>()
    val currentOrientation = Signal(0f to 0f)
    val ghostFrames = Signal<List<SphereGhostFrame>>(emptyList())
    val targets = Signal<List<SphereTarget>>(emptyList())
    /** Horizontal and vertical field of view of the lens in landscape, written by the camera. */
    val fov = Signal(60f to 45f)
    val autoCapture = Signal(true)

    // Claude: the stitcher aligns frames from their content; correcting headings here from neighbouring
    // frames was skewed by parallax and pushed frames further off than the gyro ever drifts.
    private val pending = ArrayDeque<SphereOrientation>()

    fun reset() {
        frames.value = listOf()
        orientations.clear()
        ghostFrames.value = emptyList()
        targets.value = emptyList()
        pending.clear()
    }

    /** Sets targets for everything above and below the horizon ring, for a 3D sphere whose spin already covered the horizon. */
    fun startPoleFill(refAzimuth: Float) {
        targets.value = generateTargets(refAzimuth).filter { it.pitch != 0f }
    }

    /** Called when the camera has saved a frame shot facing ([azimuth], [pitch]). */
    fun onFrameOrientation(azimuth: Float, pitch: Float, roll: Float) {
        if (targets.value.isEmpty()) {
            targets.value = generateTargets(azimuth)
        }
        val cover = targetSpacing() * 0.5f
        targets.value = targets.value.map {
            if (!it.captured && angleBetween(it.azimuth, it.pitch, azimuth, pitch) < cover) it.copy(captured = true) else it
        }
        orientations.add(SphereOrientation(azimuth, pitch, roll))
        pending.addLast(SphereOrientation(azimuth, pitch, roll))
    }

    /** Called with the file of the frame whose orientation was last reported. */
    fun onImageSaved(path: String) {
        frames.value = frames.value + path
        val frame = pending.removeFirstOrNull() ?: return
        ghostFrames.value = ghostFrames.value + SphereGhostFrame(frame.azimuth, frame.pitch, path, frame.roll)
    }

    /** Returns a short instruction pointing at the nearest direction that still needs a photo. */
    fun hint(azimuth: Float, pitch: Float): String {
        val all = targets.value
        if (all.isEmpty()) return "Take the first photo at the horizon"
        val next = all.filter { !it.captured }.minByOrNull { angleBetween(it.azimuth, it.pitch, azimuth, pitch) }
            ?: return "All covered! Tap Stitch"
        val dPitch = next.pitch - pitch
        val dAz = if (abs(next.pitch) > 85f) 0f else wrapDegrees(next.azimuth - azimuth)
        val text = if (abs(dAz) >= abs(dPitch)) {
            if (dAz > 0) "Turn right ${dAz.toInt()}°" else "Turn left ${(-dAz).toInt()}°"
        } else {
            if (dPitch > 0) "Tilt up ${dPitch.toInt()}°" else "Tilt down ${(-dPitch).toInt()}°"
        }
        return text
    }

    // Claude: spacing keeps ~45% overlap between neighbouring frames using the narrow side of the lens;
    // less overlap left too few matched points for the stitcher's alignment
    private fun targetSpacing(): Float = (min(fov.value.first, fov.value.second) * 0.55f).coerceAtLeast(12f)

    /** Rings of targets at fixed pitch, with fewer targets per ring toward the poles. */
    private fun generateTargets(refAzimuth: Float): List<SphereTarget> {
        val step = targetSpacing()
        val result = mutableListOf<SphereTarget>()
        val pitches = mutableListOf(0f)
        var p = step
        while (p + step * 0.5f < 90f) { pitches.add(p); pitches.add(-p); p += step }
        for ((ring, pitch) in pitches.withIndex()) {
            val count = ceil(360.0 * cos(pitch * PI / 180) / step).toInt().coerceAtLeast(1)
            // Stagger alternate rings so the frames interlock
            val offset = if (ring % 2 == 1) 180f / count else 0f
            for (i in 0 until count) {
                result.add(SphereTarget(wrapDegrees(refAzimuth + offset + i * 360f / count), pitch))
            }
        }
        val topRing = pitches.max()
        if (topRing + min(fov.value.first, fov.value.second) * 0.5f < 90f) {
            result.add(SphereTarget(refAzimuth, 90f)); result.add(SphereTarget(refAzimuth, -90f))
        }
        return result
    }
}
