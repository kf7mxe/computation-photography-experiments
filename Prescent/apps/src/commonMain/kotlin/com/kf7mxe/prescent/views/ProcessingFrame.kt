package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.GlobalNavigator
import com.kf7mxe.prescent.utils.GallerySave
import com.kf7mxe.prescent.utils.askForNotificationsOnce
import com.kf7mxe.prescent.utils.deleteFile
import com.kf7mxe.prescent.utils.requestGalleryWritePermission
import com.kf7mxe.prescent.utils.withGallerySave
import com.kf7mxe.prescent.utils.fmt
import com.lightningkite.kiteui.models.*
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.reactive.context.ReactiveContext
import com.lightningkite.reactive.context.invoke
import com.lightningkite.reactive.context.reactive
import com.lightningkite.reactive.core.Reactive
import com.lightningkite.reactive.core.Signal
import com.lightningkite.reactive.core.AppScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * Writes the layout every processing page shares into this column: a top bar with Back, [title] and Save, then the
 * [preview] filling the space below with the success and error banners over its top, and under it a settings panel
 * that the user can shrink.
 *
 * When [original] returns a path, an "Original" toggle in the preview's corner shows that input image over the
 * preview for a before/after comparison.
 *
 * Save is disabled and reads "Saving…" while [saving] is `true`. The [settings] are written below the panel's
 * header and must handle their own scrolling, so a page can keep a row fixed above the part that scrolls.
 * Both [preview] and [settings] are written again when the panel is shrunk or enlarged, so keep state and
 * one-time work such as `load {}` outside them.
 *
 * When [inputs] isn't empty, a "Crop" toggle in the panel's header offers turning, straightening and cropping. The
 * preview then shows the image at [edited] with the edit applied, and every photo [onSave] saves from one of
 * [inputs] (see [withGallerySave]) gets the edit too.
 *
 * When [snapshot] isn't `null`, undo and redo buttons step back and forth through the settings it returns (and the
 * crop), which [restore] sets back. A change is recorded once it has stood still for a moment.
 *
 * @param canSave whether Save is enabled when not [saving].
 * @param success the success banner's text, or `null` to hide it.
 * @param original the local path of the input image to compare against, or `null` to hide the toggle.
 * @param inputs the local paths of the images the page processes.
 * @param edited the local path of the image the preview shows, or `null` when there is none yet.
 * @param snapshot returns the page's settings as a value compared with `==`.
 */
fun ViewWriter.processingFrame(
    title: String,
    saving: Reactive<Boolean>,
    canSave: ReactiveContext.() -> Boolean,
    onSave: suspend () -> Unit,
    success: ReactiveContext.() -> String?,
    error: Reactive<String?>,
    original: ReactiveContext.() -> String?,
    preview: ViewWriter.() -> Unit,
    settings: ViewWriter.() -> Unit,
    inputs: List<String> = emptyList(),
    edited: ReactiveContext.() -> String? = { null },
    snapshot: (() -> Any?)? = null,
    restore: (Any?) -> Unit = {},
) {
    val edit = Signal(PhotoEdit())
    // Claude: null when the save went through a path that doesn't record its URI; the banner falls back to the newest
    val lastSaved = Signal<String?>(null)

    padded.row {
        button {
            icon(Icon.arrowBack, "Back")
            onClick { GlobalNavigator.main.goBack() }
        }
        centered.expanding.h2 { content = title }
        backgroundJobsChip()
        important.button {
            text { ::content { if (saving()) "Saving…" else "Save" } }
            ::enabled { !saving() && canSave() }
            onClick {
                val save = GallerySave(inputs, edit.value)
                askForNotificationsOnce()
                // Claude: run outside the page, so leaving it (or the app, see ProcessingService) doesn't cancel the save
                AppScope.launch {
                    requestGalleryWritePermission()
                    backgroundJobs.value += 1
                    try {
                        withGallerySave(save) { onSave() }
                        lastSaved.value = save.savedUri
                    } finally {
                        backgroundJobs.value -= 1
                    }
                }
            }
        }
    }

    val past = Signal(listOf<Pair<Any?, PhotoEdit>>())
    val future = Signal(listOf<Pair<Any?, PhotoEdit>>())
    var current = snapshot?.invoke() to edit.value
    fun step(from: Signal<List<Pair<Any?, PhotoEdit>>>, to: Signal<List<Pair<Any?, PhotoEdit>>>) {
        val target = from.value.lastOrNull() ?: return
        from.value = from.value.dropLast(1)
        to.value = to.value + listOf(current)
        current = target
        restore(target.first)
        edit.value = target.second
    }
    if (snapshot != null) launch {
        // Claude: the first look waits, so settings a page loads when it opens aren't an undo step
        delay(600)
        current = snapshot() to edit.value
        var seen = current
        while (true) {
            delay(300)
            val now = snapshot() to edit.value
            // Claude: only a state held for a whole tick is recorded, so dragging a slider is one step
            if (now != current && now == seen) {
                past.value = (past.value + listOf(current)).takeLast(50)
                future.value = emptyList()
                current = now
            }
            seen = now
        }
    }

    val editedPath = Signal<String?>(null)
    var renderJob: Job? = null
    reactive {
        val path = edited()
        val e = edit()
        renderJob?.cancel()
        renderJob = launch {
            val rendered = if (path == null || e == PhotoEdit()) null else {
                delay(150)
                editedPreview(path, e)
            }
            editedPath.value?.let(::deleteFile)
            editedPath.value = rendered
        }
    }

    val settingsExpanded = Signal(true)
    val showOriginal = Signal(false)
    val editing = Signal(false)
    expanding.swapping(current = { settingsExpanded() }) { expanded ->
        col {
            weight(if (expanded) 1f else 3f).frame {
                preview()
                // Claude: opaque, so the unedited preview underneath doesn't show around a cropped one
                shownWhen { editedPath() != null }.themed(ThemeDerivation { it.withBack }).image {
                    scaleType = ImageScaleType.Fit
                    ::source { editedPath()?.let { localImage(it) } }
                }
                // Claude: KiteUI has no press-and-hold event outside canvas, so the comparison is a toggle
                shownWhen { showOriginal() && original() != null }.image {
                    ::source { original()?.let { localImage(it) } }
                }
                atBottomEnd.shownWhen { original() != null }.toggleButton {
                    text("Original")
                    checked bind showOriginal
                }
                atTopCenter.col {
                    shownWhen { success() != null }.card.padded.col {
                        text { ::content { success() ?: "" } }
                        row {
                            fun saved() = lastSaved.value ?: latestSavedMedia().value
                            button { text("Open"); onClick { saved()?.let(::openInPhotoViewer) } }
                            button { text("Share"); onClick { saved()?.let(::shareMedia) } }
                            button { text("Edit in…"); onClick { saved()?.let(::editMedia) } }
                        }
                    }
                    shownWhen { error() != null }.card.padded.text { ::content { error() ?: "" } }
                }
            }
            weight(1f).col {
                row {
                    centered.expanding.h3 { ::content { if (editing()) "Crop & rotate" else "Settings" } }
                    if (snapshot != null) {
                        button {
                            text("↶")
                            ::enabled { past().isNotEmpty() }
                            onClick { step(past, future) }
                        }
                        button {
                            text("↷")
                            ::enabled { future().isNotEmpty() }
                            onClick { step(future, past) }
                        }
                    }
                    if (inputs.isNotEmpty()) toggleButton {
                        text("Crop")
                        checked bind editing
                    }
                    button {
                        icon(if (expanded) Icon.collapse else Icon.expand, if (expanded) "Shrink settings" else "Enlarge settings")
                        onClick { settingsExpanded.value = !expanded }
                    }
                }
                expanding.swapping(current = { editing() }) { isEditing ->
                    col {
                        if (isEditing) photoEditTools(edit) else settings()
                    }
                }
            }
        }
    }
}

/** Writes the turn, straighten, aspect ratio and zoom controls for [edit]. */
private fun ViewWriter.photoEditTools(edit: Signal<PhotoEdit>) {
    expanding.scrolling.col {
        row {
            button {
                text("⟲ 90°")
                onClick { edit.value = edit.value.copy(rotation90 = (edit.value.rotation90 + 3) % 4) }
            }
            button {
                text("⟳ 90°")
                onClick { edit.value = edit.value.copy(rotation90 = (edit.value.rotation90 + 1) % 4) }
            }
            expanding.space()
            button {
                text("Reset")
                ::enabled { edit() != PhotoEdit() }
                onClick { edit.value = PhotoEdit() }
            }
        }

        val straighten = edit.lens(get = { it.straightenDegrees }, modify = { e, v -> e.copy(straightenDegrees = v) })
        text { ::content { "Straighten ${straighten().fmt()}°" } }
        slider { range(-15f, 15f, 0.5f); value bind straighten }
        // Claude: buckets 30° wide over −15…15 meet only at 0, so the only tick is on level
        tickEvery(straighten, 30f)

        text("Aspect ratio")
        scrollingHorizontally.row {
            listOf(null to "Original", 1f to "1:1", 4f / 3 to "4:3", 1.5f to "3:2", 16f / 9 to "16:9").forEach { (aspect, name) ->
                toggleButton {
                    text(name)
                    checked bind edit.lens(get = { it.aspect == aspect }, modify = { e, on -> if (on) e.copy(aspect = aspect) else e })
                }
            }
        }

        val zoom = edit.lens(get = { it.zoom }, modify = { e, v -> e.copy(zoom = v) })
        text { ::content { "Zoom ${zoom().fmt()}×" } }
        slider { range(1f, 4f, 0.1f); value bind zoom }
    }
}

/**
 * Sets each of [signals] to the item at the same index of [values], a list as made by mapping [signals] to their
 * values; a page's undo snapshot of its settings.
 */
@Suppress("UNCHECKED_CAST")
fun restoreSignals(signals: List<Signal<*>>, values: Any?) {
    signals.zip(values as List<*>).forEach { (signal, value) -> (signal as Signal<Any?>).value = value }
}
