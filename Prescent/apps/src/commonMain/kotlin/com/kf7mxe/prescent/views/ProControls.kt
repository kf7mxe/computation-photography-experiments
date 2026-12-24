package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.utils.fmt
import com.lightningkite.kiteui.models.*
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.reactive.context.invoke
import com.lightningkite.reactive.core.Signal
import com.lightningkite.reactive.extensions.equalTo
import kotlin.math.roundToInt

/** A manual setting in Photo mode's Pro controls. */
enum class ProSetting(val label: String) { Shutter("Shutter"), Iso("ISO"), WhiteBalance("WB"), Focus("Focus") }

/**
 * Holds Photo mode's manual controls, shared between the camera page and the camera.
 *
 * Each setting is a slider position where `0` means automatic; the camera fills in the stops it supports.
 */
class ProControls {
    val on = Signal(false)
    /** The setting the slider adjusts. */
    val selected = Signal(ProSetting.Shutter)
    val shutter = Signal(0f)
    val iso = Signal(0f)
    val whiteBalance = Signal(0f)
    val focus = Signal(0f)

    /** Shutter times the camera supports, in nanoseconds, shortest first. Set by the camera. */
    val shutterStops = Signal(emptyList<Long>())
    /** ISO values the camera supports, lowest first. Set by the camera. */
    val isoStops = Signal(emptyList<Int>())
    /** The closest focus in diopters, `0` for a fixed-focus lens. Set by the camera. */
    val minFocusDiopters = Signal(0f)
    /** What the camera is using right now, such as "1/120 s · ISO 400". Set by the camera. */
    val live = Signal("")

    fun position(setting: ProSetting) = when (setting) {
        ProSetting.Shutter -> shutter
        ProSetting.Iso -> iso
        ProSetting.WhiteBalance -> whiteBalance
        ProSetting.Focus -> focus
    }

    /** Returns the manual shutter time in nanoseconds, or `null` for automatic. */
    fun shutterNs(): Long? = shutterStops.value.getOrNull(shutter.value.roundToInt() - 1)

    /** Returns the manual ISO, or `null` for automatic. */
    fun isoValue(): Int? = isoStops.value.getOrNull(iso.value.roundToInt() - 1)

    /** Returns the manual focus in diopters (`0` is infinity), or `null` for autofocus. */
    fun focusDiopters(): Float? {
        val p = focus.value.roundToInt()
        return if (p == 0) null else (p - 1) / FOCUS_STEPS.toFloat() * minFocusDiopters.value
    }

    /** Returns the white-balance preset: `0` automatic, then Daylight, Cloudy, Tungsten and Fluorescent. */
    fun whiteBalancePreset(): Int = whiteBalance.value.roundToInt()
}

// Claude: slider position 1 is infinity, so the focus slider has FOCUS_STEPS + 1 manual positions
private const val FOCUS_STEPS = 48
private val whiteBalanceNames = listOf("Auto", "Daylight", "Cloudy", "Tungsten", "Fluorescent")

/** Returns [ns] as a photographer writes a shutter time, such as "1/125" or "1 s". */
fun shutterText(ns: Long): String = if (ns >= 500_000_000L) "${(ns / 1e9f).fmt()} s" else "1/${(1e9 / ns).roundToInt()}"

/** Returns the focus distance for [diopters], such as "∞" or "0.5 m". */
fun focusText(diopters: Float): String = if (diopters <= 0f) "∞" else "${(1 / diopters).fmt()} m"

/** Shows chips for each manual setting with its value, and one slider for the chosen one. */
fun ElementWriter.CanAddTheme.proPanel(pro: ProControls) {
    overlayCard.padded.col {
        row {
            for (setting in ProSetting.entries) {
                expanding.shownWhen { setting != ProSetting.Focus || pro.minFocusDiopters() > 0f }.toggleButton {
                    col {
                        centered.subtext(setting.label)
                        centered.text {
                            ::content {
                                val p = pro.position(setting)().roundToInt()
                                when {
                                    setting == ProSetting.WhiteBalance -> whiteBalanceNames.getOrElse(p) { "Auto" }
                                    p == 0 -> "Auto"
                                    setting == ProSetting.Shutter -> pro.shutterStops().getOrNull(p - 1)?.let(::shutterText) ?: "Auto"
                                    setting == ProSetting.Iso -> pro.isoStops().getOrNull(p - 1)?.toString() ?: "Auto"
                                    else -> focusText((p - 1) / FOCUS_STEPS.toFloat() * pro.minFocusDiopters())
                                }
                            }
                        }
                    }
                    checked bind pro.selected.equalTo(setting)
                }
            }
        }
        swapping(current = {
            val setting = pro.selected()
            setting to when (setting) {
                ProSetting.Shutter -> pro.shutterStops().size
                ProSetting.Iso -> pro.isoStops().size
                ProSetting.WhiteBalance -> whiteBalanceNames.lastIndex
                ProSetting.Focus -> FOCUS_STEPS + 1
            }
        }) { (setting, steps) ->
            slider {
                range(0f, steps.toFloat().coerceAtLeast(1f), 1f)
                value bind pro.position(setting)
            }
        }
        centered.subtext { ::content { pro.live() } }
    }
}
