package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.FullscreenPage
import com.kf7mxe.prescent.GlobalNavigator
import com.kf7mxe.prescent.algorithmStore
import com.kf7mxe.prescent.alignmentStore
import com.kf7mxe.prescent.caCorrectionStore
import com.kf7mxe.prescent.contrastSharpeningStore
import com.kf7mxe.prescent.dehazeStore
import com.kf7mxe.prescent.hdrLooksStore
import com.kf7mxe.prescent.hotPixelFixStore
import com.kf7mxe.prescent.jointDenoiseStore
import com.kf7mxe.prescent.lensCorrectionStore
import com.kf7mxe.prescent.nightLooksStore
import com.kf7mxe.prescent.shakeFixStore
import com.kf7mxe.prescent.smartFrameSelectionStore
import com.kf7mxe.prescent.smartNRStore
import com.kf7mxe.prescent.utils.KEEP_MARKER
import com.kf7mxe.prescent.utils.askForNotificationsOnce
import com.kf7mxe.prescent.utils.deleteFile
import com.kf7mxe.prescent.utils.requestGalleryReadPermission
import com.kf7mxe.prescent.utils.requestGalleryWritePermission
import com.kf7mxe.prescent.utils.readTextFile
import com.kf7mxe.prescent.utils.writeTextFile
import com.lightningkite.kiteui.*
import com.lightningkite.kiteui.locale.RenderSize
import com.lightningkite.kiteui.locale.renderToString
import com.lightningkite.kiteui.models.*
import com.lightningkite.kiteui.navigation.Page
import com.lightningkite.kiteui.reactive.PersistentProperty
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.kiteui.views.l2.*
import com.lightningkite.reactive.context.ReactiveContext
import com.lightningkite.reactive.context.invoke
import com.lightningkite.reactive.context.reactive
import com.lightningkite.reactive.core.AppScope
import com.lightningkite.reactive.core.Constant
import com.lightningkite.reactive.core.Reactive
import com.lightningkite.reactive.core.Signal
import com.lightningkite.reactive.core.remember
import com.lightningkite.reactive.extensions.equalTo
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.datetime.DateTimeUnit
import kotlinx.datetime.TimeZone
import kotlinx.datetime.minus
import kotlinx.datetime.toLocalDateTime
import kotlinx.datetime.todayIn
import kotlinx.serialization.KSerializer
import kotlinx.serialization.builtins.MapSerializer
import kotlinx.serialization.builtins.serializer
import kotlinx.serialization.json.Json
import kotlin.time.Clock
import kotlin.time.Instant

@Routable("/gallery")
class GalleryPage : Page, FullscreenPage {
    override val title: Reactive<String> get() = Constant("Gallery")

    /** A raw capture set; [kind] is its folder in app storage: `brackets`, `nightsight` or `focusstack`. */
    data class BracketSet(val folderName: String, val paths: List<String>, val timestamp: Long, val kind: String)

    /** One square in the grid; [thumbnail] doubles as its id, [mode] is what the day's summary counts it as. */
    private sealed interface Item { val thumbnail: String; val date: Long; val mode: String }
    private data class Saved(val media: SavedMedia) : Item {
        override val thumbnail get() = media.uri
        override val date get() = media.dateTaken
        override val mode get() = modeOf(media.name)
    }
    private data class Sphere(val path: String) : Item {
        override val thumbnail get() = path
        // Claude: sphere files are named like PANO_<epoch ms>.jpg
        override val date get() = Regex("""\d{12,}""").find(path.substringAfterLast('/'))?.value?.toLong() ?: 0L
        override val mode get() = "360°"
    }
    private data class RawSet(val set: BracketSet) : Item {
        override val thumbnail get() = set.paths.first()
        override val date get() = set.timestamp
        override val mode get() = when (set.kind) {
            "nightsight" -> "Night raw"
            "focusstack" -> "Focus raw"
            else -> "HDR raw"
        }
    }

    private sealed interface Row
    private data class Header(val title: String, val summary: String) : Row
    private data class Tiles(val items: List<Item>) : Row

    private val bracketSets: Signal<List<BracketSet>> = Signal(emptyList())
    private val spheres: Signal<List<String>> = Signal(emptyList())
    private val savedMedia: Signal<List<SavedMedia>> = Signal(emptyList())
    private val filter = Signal("all")
    private val selection = Signal(emptySet<Item>())

    private fun ReactiveContext.shownItems(): List<Item> {
        val saved = savedMedia().map { Saved(it) }
        val sphereItems = spheres().map { Sphere(it) }
        val raw = bracketSets().map { RawSet(it) }
        return when (filter()) {
            "photos" -> saved
            "spheres" -> sphereItems
            "raw" -> raw
            else -> saved + sphereItems + raw
        }
    }

    /** Splits [items] into days, newest first, each a header followed by rows of three. */
    private fun rows(items: List<Item>): List<Row> {
        val zone = TimeZone.currentSystemDefault()
        val today = Clock.System.todayIn(zone)
        return items.sortedByDescending { it.date }
            .groupBy { Instant.fromEpochMilliseconds(it.date).toLocalDateTime(zone).date }
            .flatMap { (day, dayItems) ->
                val title = when (day) {
                    today -> "Today"
                    today.minus(1, DateTimeUnit.DAY) -> "Yesterday"
                    else -> day.renderToString(RenderSize.Abbreviation, includeWeekday = true, includeYear = day.year != today.year)
                }
                val summary = dayItems.groupingBy { it.mode }.eachCount().entries
                    .joinToString(" · ") { (mode, count) -> "$count ${if (mode == "Photo" && count > 1) "Photos" else mode}" }
                listOf(Header(title, summary)) + dayItems.chunked(3).map { Tiles(it) }
            }
    }

    private fun badge(item: Item): String? = when (item) {
        // Claude: MediaStore video URIs live under /video/
        is Saved -> if ("/video/" in item.media.uri) "▶" else null
        is Sphere -> if (rightEyePath(item.path) != null) "3D 360°" else "360°"
        is RawSet -> "${item.set.paths.size}"
    }

    private suspend fun reloadSavedMedia() {
        savedMedia.value = withContext(Dispatchers.Default) { loadSavedMedia() }
    }

    private fun toggle(item: Item) {
        selection.value = if (item in selection.value) selection.value - item else selection.value + item
    }

    override fun ElementWriter.CanAddTheme.render() {
        col {
            shownWhen { selection().isEmpty() }.padded.row {
                button {
                    icon(Icon.arrowBack, "Back")
                    onClick { GlobalNavigator.main.goBack() }
                }
                centered.expanding.h2 { content = "Gallery" }
                backgroundJobsChip()
            }
            shownWhen { selection().isNotEmpty() }.padded.row {
                centered.expanding.h3 { ::content { "${selection().size} selected" } }
                button {
                    text("Share")
                    ::enabled { selection().any { it is Saved } }
                    onClick { shareMediaList(selection.value.filterIsInstance<Saved>().map { it.media.uri }) }
                }
                button {
                    text("Delete")
                    onClick { deleteDialog(selection.value) }
                }
                button {
                    text("Process…")
                    ::enabled { selection().any { it is RawSet } }
                    onClick { processDialog(selection.value.filterIsInstance<RawSet>().map { it.set }) }
                }
                button {
                    text("Cancel")
                    onClick { selection.value = emptySet() }
                }
            }

            load {
                bracketSets.value = loadBracketSetsFromDisk()
                spheres.value = loadPhotoSpheresFromDisk()
            }
            load {
                // Claude: asked once per launch; Android stops showing the prompt by itself after two refusals
                if (canSeeAllMedia.value == null) {
                    canSeeAllMedia.value = requestGalleryReadPermission()
                    reloadSavedMedia()
                }
            }
            // Claude: reloads whenever a new photo lands, including ones a batch saves while the gallery is open
            reactive {
                latestSavedMedia()()
                launch { reloadSavedMedia() }
            }
            centered.shownWhen { canSeeAllMedia() == false }.subtext("Showing only photos saved since Prescent was installed")

            shownWhen { batchStatus() != null }.padded.card.row {
                centered.expanding.text { ::content { batchStatus() ?: "" } }
                button {
                    icon(Icon.close, "Dismiss")
                    onClick { batchStatus.value = null }
                }
            }

            padded.row {
                listOf("all" to "All", "photos" to "Photos", "raw" to "Raw sets", "spheres" to "Spheres").forEach { (value, label) ->
                    expanding.toggleButton {
                        text(label)
                        checked bind filter.equalTo(value)
                    }
                }
            }
            centered.shownWhen { selection().isEmpty() && shownItems().isNotEmpty() }.subtext("Long-press to select several")

            expanding.frame {
                recyclerView {
                    childrenMultipleTypes(
                        items = { rows(shownItems()) },
                        id = { row -> if (row is Header) "header ${row.title}" else "tiles ${(row as Tiles).items.first().thumbnail}" },
                    ) {
                        elementsMatching { it is Header } renderedAs { row ->
                            padded.col {
                                h3 { ::content { (row() as? Header)?.title ?: "" } }
                                subtext { ::content { (row() as? Header)?.summary ?: "" } }
                            }
                        }
                        elementsMatching { it is Tiles } renderedAs { row ->
                            row {
                                for (i in 0..2) {
                                    val item = remember { (row() as? Tiles)?.items?.getOrNull(i) }
                                    // Claude: the frame stays when the slot is empty so the last row's tiles keep their width
                                    expanding.sizeConstraints(aspectRatio = 1.0).frame {
                                        shownWhen { item() != null }.button {
                                            frame {
                                                image {
                                                    scaleType = ImageScaleType.Crop
                                                    ::source { item()?.let { localImage(it.thumbnail) } }
                                                }
                                                atBottomEnd.shownWhen { item()?.let(::badge) != null }.card.text {
                                                    ::content { item()?.let(::badge) ?: "" }
                                                }
                                                atTopEnd.shownWhen { item() in selection() }.important.card.text("✓")
                                            }
                                            onClick {
                                                val it = item() ?: return@onClick
                                                if (selection.value.isNotEmpty()) toggle(it) else when (it) {
                                                    is Saved -> savedDialog(it.media.uri)
                                                    is Sphere -> GlobalNavigator.main.navigate(SphereViewerPage(it.path))
                                                    is RawSet -> rawSetDialog(it.set)
                                                }
                                            }
                                            onLongClick { item()?.let(::toggle) }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                centered.shownWhen { shownItems().isEmpty() }.col {
                    text("Nothing here yet.")
                    subtext("Photos, raw sets and spheres you capture show up here.")
                }
            }
        }
    }

    private fun Button.savedDialog(uri: String) {
        dialog { close ->
            card.padded.col {
                sizeConstraints(height = 16.rem).image { source = localImage(uri) }
                row {
                    expanding.important.button { text("Open"); onClick { close(); openInPhotoViewer(uri) } }
                    expanding.button { text("Share"); onClick { close(); shareMedia(uri) } }
                    expanding.button { text("Edit in…"); onClick { close(); editMedia(uri) } }
                }
            }
        }
    }

    private fun Button.rawSetDialog(set: BracketSet) {
        val dir = set.paths.first().substringBeforeLast('/')
        val kept = Signal(readTextFile("$dir/$KEEP_MARKER") != null)
        val saved = readTextFile("$dir/prescent-hdr.json") != null || readTextFile("$dir/prescent-night.json") != null
        dialog { close ->
            card.padded.col {
                h2 { content = set.folderName }
                text("${set.paths.size} frames")
                if (saved) subtext("Opens with the settings it was last saved with")
                row {
                    expanding.col {
                        text("Keep forever")
                        subtext("Otherwise raw sets are cleared after the time set in Storage")
                    }
                    switch { checked bind kept }
                }
                reactive {
                    if (kept()) writeTextFile("$dir/$KEEP_MARKER", "") else deleteFile("$dir/$KEEP_MARKER")
                }
                if (set.kind == "focusstack") important.button {
                    text("Open in Focus stack")
                    onClick { close(); GlobalNavigator.main.navigate(FocusStackPage(set.paths)) }
                }
                button {
                    text("Open in HDR")
                    onClick { close(); GlobalNavigator.main.navigate(HdrProcessingPage(set.paths)) }
                }
                button {
                    text("Open in Night")
                    onClick { close(); GlobalNavigator.main.navigate(NightSightPage(set.paths)) }
                }
                button {
                    text("Delete")
                    onClick { close(); this@rawSetDialog.deleteDialog(setOf(RawSet(set))) }
                }
            }
        }
    }

    private fun Button.deleteDialog(items: Set<Item>) {
        val saved = items.filterIsInstance<Saved>().map { it.media.uri }
        val sphereItems = items.filterIsInstance<Sphere>().map { it.path }
        val raw = items.filterIsInstance<RawSet>().map { it.set }
        val kept = raw.count { readTextFile(it.paths.first().substringBeforeLast('/') + "/" + KEEP_MARKER) != null }
        dialog { close ->
            card.padded.col {
                h2 { content = "Delete ${items.size} ${if (items.size == 1) "item" else "items"}?" }
                if (saved.isNotEmpty()) text("Android asks once more before removing photos from the device gallery.")
                if (sphereItems.isNotEmpty()) text("Spheres are removed from the app; their copies in Pictures/Prescent/PhotoSphere are kept.")
                if (kept == 1 && raw.size == 1) text("This raw set is marked Keep forever.")
                else if (kept > 0) text("$kept of these raw sets are marked Keep forever.")
                row {
                    expanding.button {
                        text("Cancel")
                        onClick { close() }
                    }
                    expanding.important.button {
                        text("Delete")
                        onClick {
                            raw.forEach { deleteBracketSetFromDisk(it) }
                            bracketSets.value -= raw
                            sphereItems.forEach { deletePhotoSphereFromDisk(it) }
                            spheres.value -= sphereItems
                            if (saved.isNotEmpty()) deleteSavedMedia(saved) { AppScope.launch { reloadSavedMedia() } }
                            selection.value = emptySet()
                            close()
                        }
                    }
                }
            }
        }
    }

    private fun Button.processDialog(sets: List<BracketSet>) {
        val kind = Signal("hdr")
        dialog { close ->
            card.padded.col {
                h2 { content = "Process ${sets.size} raw ${if (sets.size == 1) "set" else "sets"}" }
                row {
                    expanding.toggleButton { text("HDR"); checked bind kind.equalTo("hdr") }
                    expanding.toggleButton { text("Night"); checked bind kind.equalTo("night") }
                }
                subtext("Each is saved to the gallery at full size, one after another, in the background.")
                shownWhen { kind() == "hdr" }.col {
                    val hdrChoices = listOf("Current defaults" to defaultHdrSettings()) + savedLooks(hdrLooksStore, HdrSettings.serializer())
                    hdrChoices.forEach { (name, settings) ->
                        button {
                            text(name)
                            onClick {
                                close()
                                selection.value = emptySet()
                                processSets(sets) { paths ->
                                    processHdr(paths, settings, maxSize = 0)?.also {
                                        writeTextFile(sidecar(paths, "prescent-hdr.json"), Json.encodeToString(HdrSettings.serializer(), settings))
                                    }
                                }
                            }
                        }
                    }
                }
                shownWhen { kind() == "night" }.col {
                    val nightChoices = listOf("Current defaults" to NightLook(NightSightAlgorithm.AVERAGE, false, 0.6f, false, 1.5f)) +
                        savedLooks(nightLooksStore, NightLook.serializer())
                    nightChoices.forEach { (name, look) ->
                        button {
                            text(name)
                            onClick {
                                close()
                                selection.value = emptySet()
                                processSets(sets) { paths ->
                                    processNightSight(
                                        paths,
                                        algorithm = look.algorithm,
                                        useLuckyPreFilter = look.useLucky && look.algorithm.supportsLuckyPreFilter,
                                        luckyKeepFraction = look.luckyFraction,
                                        starTrail = look.starTrail,
                                        brightnessBoost = look.brightnessBoost,
                                    )?.also {
                                        writeTextFile(sidecar(paths, "prescent-night.json"), Json.encodeToString(NightLook.serializer(), look))
                                    }
                                }
                            }
                        }
                    }
                }
                button { text("Cancel"); onClick { close() } }
            }
        }
    }
}

/** Progress or outcome of the last batch started from the gallery, or `null` once dismissed. */
private val batchStatus = Signal<String?>(null)

/** Whether the gallery may list every Prescent photo on the device, or `null` before it has asked. */
private val canSeeAllMedia = Signal<Boolean?>(null)

/** Runs [process] on each of [sets] in turn, outside any page, counted as one job in [backgroundJobs] while it runs. */
private fun processSets(sets: List<GalleryPage.BracketSet>, process: suspend (paths: List<String>) -> String?) {
    askForNotificationsOnce()
    AppScope.launch {
        requestGalleryWritePermission()
        var saved = 0
        // Claude: one job for the whole batch; dropping to zero between sets would stop ProcessingService, which
        // Android 12+ won't let us restart from the background
        backgroundJobs.value += 1
        try {
            sets.forEachIndexed { i, set ->
                batchStatus.value = "Processing set ${i + 1} of ${sets.size}…"
                try {
                    if (process(set.paths) != null) saved++
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    e.printStackTrace()
                }
            }
        } finally {
            backgroundJobs.value -= 1
        }
        batchStatus.value = if (saved == sets.size) "Saved ${sets.size} to the gallery" else "Saved $saved of ${sets.size} to the gallery; the rest failed"
    }
}

/** Returns where a processing page keeps the settings a set was saved with: the file [name] beside its frames. */
private fun sidecar(paths: List<String>, name: String) = paths.first().substringBeforeLast('/') + "/" + name

/** Returns the looks saved in [store] (see [looksRow]), sorted by name. */
private fun <T> savedLooks(store: PersistentProperty<String>, serializer: KSerializer<T>): List<Pair<String, T>> =
    try {
        Json.decodeFromString(MapSerializer(String.serializer(), serializer), store.value).toList().sortedBy { it.first }
    } catch (e: Exception) {
        emptyList()
    }

/** Returns the HDR settings the HDR page starts with when a set has none saved. */
private fun defaultHdrSettings() = HdrSettings(
    algorithm = algorithmStore.value.ifBlank { "Hybrid" },
    alignment = alignmentStore.value.ifBlank { "MTB" },
    smartFrameSelection = smartFrameSelectionStore.value.toBoolean(),
    enableHotPixelFix = hotPixelFixStore.value.toBoolean(),
    enableShakeFix = shakeFixStore.value.toBoolean(),
    enableCACorrection = caCorrectionStore.value.toBoolean(),
    enableLensCorrection = lensCorrectionStore.value.toBoolean(),
    enableSmartNR = smartNRStore.value.toBoolean(),
    enableContrastSharpening = contrastSharpeningStore.value.toBoolean(),
    enableJointDenoise = jointDenoiseStore.value.toBoolean(),
    enableDehaze = dehazeStore.value.toBoolean(),
)

/** Returns the camera mode a gallery file called [name] was saved by, like `HDR`, read from its name's prefix. */
private fun modeOf(name: String): String {
    val n = name.lowercase().removePrefix("prescent_")
    return listOf(
        "hdr" to "HDR", "nightsight" to "Night", "astro" to "Astro", "startrail" to "Star trails",
        "composite" to "Composite", "focusstack" to "Focus", "spatial" to "Spatial", "portrait" to "Portrait",
        "photosphere" to "Sphere", "pano" to "Sphere", "document" to "Scan", "longexposure" to "Long exp",
        "magnify" to "Magnify", "timelapse" to "Timelapse", "quadbayer" to "Full-res",
    ).firstOrNull { n.startsWith(it.first) }?.second ?: "Photo"
}

/** A photo or video Prescent saved to the device gallery: its `content://` [uri], when it was taken, and its file [name]. */
data class SavedMedia(val uri: String, val dateTaken: Long, val name: String)

expect fun loadBracketSetsFromDisk(): List<GalleryPage.BracketSet>
expect fun deleteBracketSetFromDisk(bracketSet: GalleryPage.BracketSet)

/** Returns the paths of stitched photo spheres saved by the app, newest first. */
expect fun loadPhotoSpheresFromDisk(): List<String>
expect fun deletePhotoSphereFromDisk(path: String)

/** Returns the photos and videos Prescent saved to the device gallery, newest first. */
expect fun loadSavedMedia(): List<SavedMedia>

/** Returns the newest photo or video Prescent saved to the device gallery, updated as new ones arrive, or `null` if there are none. */
expect fun latestSavedMedia(): Signal<String?>

/** Opens the gallery item [uri] in the device's own photo viewer. */
expect fun openInPhotoViewer(uri: String)

/** Opens the system share sheet for the gallery item [uri]. */
expect fun shareMedia(uri: String)

/** Opens the system share sheet for several gallery items at once. */
expect fun shareMediaList(uris: List<String>)

/**
 * Deletes the gallery items [uris] and then calls [onDone].
 *
 * On Android 11 and later the system asks the user to confirm first; [onDone] is called whether or not they agree.
 */
expect fun deleteSavedMedia(uris: List<String>, onDone: () -> Unit)

/** Offers the apps that can edit the gallery item [uri], such as Google Photos or Snapseed. */
expect fun editMedia(uri: String)
