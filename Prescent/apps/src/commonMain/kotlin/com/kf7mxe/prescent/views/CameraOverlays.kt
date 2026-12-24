package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.GlobalNavigator
import com.kf7mxe.prescent.utils.performHapticFeedback
import com.lightningkite.kiteui.models.*
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.reactive.context.awaitOnce
import com.lightningkite.reactive.context.invoke
import com.lightningkite.reactive.context.reactive
import com.lightningkite.reactive.core.Reactive
import kotlin.math.floor

/** A card that lets the camera preview show through, for panels drawn over it. */
val ElementWriter.CanAddTheme.overlayCard: ElementWriter.CanAddTheme
    get() = themed(ThemeDerivation {
        it[CardSemantic].theme.copy(id = "overlayCard", cascading = false, background = Color.black.applyAlpha(0.55f)).withBack
    })

/**
 * Writes a small "Processing N" chip that shows while photos are being processed in the background; tapping it
 * opens the Gallery, where they appear as they finish.
 */
fun ViewWriter.backgroundJobsChip() {
    shownWhen { backgroundJobs() > 0 }.button {
        row {
            centered.sizeConstraints(width = 1.rem, height = 1.rem).activityIndicator()
            centered.text { ::content { "Processing ${backgroundJobs()}" } }
        }
        onClick { if (GlobalNavigator.main.currentPage.awaitOnce() !is GalleryPage) GlobalNavigator.main.navigate(GalleryPage()) }
    }
}

/** Gives a light haptic tick each time [value] crosses a multiple of [step], like a detent on a dial. */
fun ElementWriter.tickEvery(value: Reactive<Float>, step: Float) {
    var last: Float? = null
    reactive {
        // Claude: the tiny offset keeps a value sitting exactly on a detent from flickering between buckets
        val bucket = floor(value() / step + 0.0001f)
        if (last != null && bucket != last) performHapticFeedback()
        last = bucket
    }
}
