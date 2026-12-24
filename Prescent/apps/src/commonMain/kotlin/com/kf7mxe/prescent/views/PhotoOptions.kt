package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.photoDeblurStore
import com.kf7mxe.prescent.photoFindPagesStore
import com.kf7mxe.prescent.photoFlashFusionStore
import com.kf7mxe.prescent.photoMergeStore
import com.kf7mxe.prescent.photoSuperZoomStore
import com.lightningkite.kiteui.*
import com.lightningkite.kiteui.models.*
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.reactive.context.invoke
import com.lightningkite.reactive.context.reactive
import com.lightningkite.reactive.core.Signal
import com.lightningkite.reactive.extensions.equalTo

/**
 * Holds Photo mode's controls and automatic steps, shared between the camera page and the camera.
 *
 * Incrementing [trigger] takes a photo, which is processed in the background and saved to the gallery;
 * incrementing [scanTrigger] photographs the page the camera found and opens it for scanning.
 */
class PhotoOptions {
    /** Whether Photo mode is selected. */
    val active = Signal(false)
    val trigger = Signal(0)
    val scanTrigger = Signal(0)
    val zoom = Signal(1f)
    val flash = Signal(false)

    /** Whether several quick frames are merged into one, for less noise; blurry frames are left out. */
    val merge = Signal(true)
    /** Whether a single photo's shake blur is undone from the gyroscope's record of it. */
    val deblur = Signal(true)
    /** Whether zoomed photos are built from a burst, for real extra detail. */
    val superZoom = Signal(true)
    /** Whether a flash photo is paired with one without flash, keeping the natural light. */
    val flashFusion = Signal(true)
    /** Whether the camera looks for document pages and offers to scan them. */
    val findPages = Signal(true)

    /** Whether the camera currently sees a page. Set by the camera. */
    val pageFound = Signal(false)
}

/** Shows Photo mode's page-scan offer, and reads its options from Settings. */
fun ElementWriter.CanAddTheme.photoPanel(photo: PhotoOptions) {
    overlayCard.padded.col {
        load {
            photo.merge.value = photoMergeStore().toBoolean()
            photo.deblur.value = photoDeblurStore().toBoolean()
            photo.superZoom.value = photoSuperZoomStore().toBoolean()
            photo.flashFusion.value = photoFlashFusionStore().toBoolean()
            photo.findPages.value = photoFindPagesStore().toBoolean()
        }
        shownWhen { photo.findPages() && photo.pageFound() }.important.button {
            text("📄 Page found — Scan")
            onClick { photo.scanTrigger.value += 1 }
        }
    }
}
