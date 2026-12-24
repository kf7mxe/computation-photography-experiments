package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.utils.fmt
import com.lightningkite.kiteui.models.ImageScaleType
import com.lightningkite.kiteui.models.SizeConstraints
import com.lightningkite.kiteui.models.rem
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.reactive.context.invoke
import com.lightningkite.reactive.context.reactive
import com.lightningkite.reactive.core.Signal

/**
 * Holds the settings and live progress of a night sky capture (star trails or astrophotography), shared between
 * the camera page and the camera.
 *
 * Setting [running] to `true` starts capturing; setting it back to `false` stops after the current frame and
 * saves the result to the gallery.
 */
class NightSkyCapture {
    /** Whether a night sky mode is selected. */
    val active = Signal(false)
    /** Whether that mode is astrophotography (stars as points, averaged) rather than star trails. */
    val astro = Signal(false)
    /** Whether that mode is live composite (light painting, fireworks): focus stays where autofocus put it. */
    val composite = Signal(false)
    val running = Signal(false)
    /** Whether the phone has been still enough for long exposures, as on a tripod. Set by the camera. */
    val steady = Signal(false)

    val exposureSeconds = Signal(4f)
    val iso = Signal(800f)
    /** Whether older parts of the trails fade, giving each star a comet-like tail. */
    val comet = Signal(false)
    /** Whether astrophotography first searches for the focus at which stars are sharpest. */
    val starFocus = Signal(true)
    /** Whether astrophotography adds meteors back onto the result; satellites and planes are always removed. */
    val keepMeteors = Signal(true)

    /** Longest exposure the current camera allows, set by the camera. */
    val maxExposureSeconds = Signal(30f)
    /** Highest ISO the current camera allows, set by the camera. */
    val maxIso = Signal(3200f)

    val frameCount = Signal(0)
    /** Frames that made it into the result; astrophotography drops frames during which the phone moved. */
    val keptCount = Signal(0)
    val meteorCount = Signal(0)
    /** What the camera is doing beyond plain frames (focusing, saving), or `null`. */
    val status = Signal<String?>(null)
    val elapsedSeconds = Signal(0)
    /** Path of a small JPEG of the trails so far, replaced after each frame. */
    val previewPath = Signal<String?>(null)
    /** Path of the last saved result, or `null` while none has been saved. */
    val resultPath = Signal<String?>(null)
}

/** Shows the star trail settings while idle, and progress with a live preview while capturing. */
fun ElementWriter.CanAddTheme.nightSkyPanel(trail: NightSkyCapture) {
    overlayCard.padded.col {
        text {
            ::content { if (trail.steady()) "✓ Steady — ready for long exposures" else "Put the phone on a tripod" }
        }
        shownWhen { !trail.running() }.col {
            text { ::content { "Exposure: ${trail.exposureSeconds().fmt()} s per frame" } }
            slider {
                step = 0.1f
                reactive {
                    // Claude: beyond ~16 s per frame stars smear into short lines within a single frame
                    val longest = if (trail.astro()) minOf(16f, trail.maxExposureSeconds()) else trail.maxExposureSeconds()
                    min = minOf(0.1f, longest)
                    max = longest
                }
                value.bind(trail.exposureSeconds)
            }
            text { ::content { "ISO: ${trail.iso().toInt()}" } }
            slider {
                min = 100f
                step = 50f
                reactive { max = trail.maxIso() }
                value.bind(trail.iso)
            }
            shownWhen { !trail.astro() && !trail.composite() }.row {
                expanding.text("Comet tails")
                switch { checked bind trail.comet }
            }
            shownWhen { trail.astro() }.row {
                expanding.text("Focus on stars first")
                switch { checked bind trail.starFocus }
            }
            shownWhen { trail.astro() }.row {
                expanding.text("Keep meteors")
                switch { checked bind trail.keepMeteors }
            }
            shownWhen { trail.astro() }.subtext("Stars stay sharp points: the sky is aligned on the stars and RAW frames are averaged. A few minutes in total works well.")
            shownWhen { trail.composite() }.subtext("The first frame is the base; later frames only add light that is brighter than before, like light painting, fireworks or traffic. Try 1–2 s at a low ISO.")
            subtext {
                ::content {
                    if (trail.composite()) "Focus is locked where it is now. Press the shutter to start, and again to stop and save."
                    else "Focus is fixed at infinity. Press the shutter to start, and again to stop and save."
                }
            }
            shownWhen { trail.resultPath() != null }.text("✓ Saved to gallery")
        }
        shownWhen { trail.running() }.col {
            text {
                ::content {
                    val s = trail.elapsedSeconds()
                    val frames = if (trail.astro()) "${trail.keptCount()} of ${trail.frameCount()}" else "${trail.frameCount()}"
                    "$frames frames · ${s / 60}:${(s % 60).toString().padStart(2, '0')}"
                }
            }
            shownWhen { trail.status() != null }.text { ::content { trail.status() ?: "" } }
            shownWhen { trail.meteorCount() > 0 }.text { ::content { "☄ ${trail.meteorCount()} meteor(s) caught" } }
            shownWhen { trail.astro() && trail.keptCount() < trail.frameCount() }.subtext("Frames where the phone moved are left out")
            subtext("Press the shutter to stop and save")
        }
        shownWhen { trail.previewPath() != null }.sizedBox(SizeConstraints(width = 10.rem, height = 10.rem)).image {
            scaleType = ImageScaleType.Fit
            reactive { trail.previewPath()?.let { source = localImage(it) } }
        }
    }
}
