package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.FullscreenPage
import com.kf7mxe.prescent.GlobalNavigator
import com.kf7mxe.prescent.bracketCountStore
import com.kf7mxe.prescent.evOffsetStore
import com.kf7mxe.prescent.utils.DisplayOrientation
import com.kf7mxe.prescent.utils.copyFileReferencesToPaths
import com.kf7mxe.prescent.utils.displayOrientation
import com.kf7mxe.prescent.utils.performHapticFeedback
import com.kf7mxe.prescent.utils.fmt
import com.lightningkite.kiteui.*
import com.lightningkite.kiteui.models.*
import com.lightningkite.kiteui.navigation.Page
import com.lightningkite.kiteui.navigation.mainPageNavigator
import com.lightningkite.kiteui.reactive.AppState
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.reactive.context.invoke
import com.lightningkite.reactive.core.AppScope
import com.lightningkite.reactive.core.Signal
import com.lightningkite.reactive.context.reactive
import com.lightningkite.reactive.extensions.equalTo
import kotlinx.coroutines.*
import kotlin.math.abs
import kotlin.math.roundToInt

class CameraPage : Page, FullscreenPage {

    val bracketCount = Signal(3)
    val evOffset = Signal(2.0f)
    val shutterTrigger = Signal(0)
    val isHdrMode = Signal(true)
    val cameraLens = Signal(0)
    val cameraLabels = Signal(listOf(0 to "Back", 1 to "Front"))

    val isNightSight = Signal(false)
    val nightSightFrameCount = Signal(8)
    val nightSightCaptureTrigger = Signal(0)

    val isFocusStacking = Signal(false)
    val focusStackFrameCount = Signal(6)
    val focusStackCaptureTrigger = Signal(0)

    val isSpatial = Signal(false)
    val spatialCaptureTrigger = Signal(0)

    val isSphere3d = Signal(false)
    val sphere3dTrigger = Signal(0)
    val sphere3dProgress = Signal(0f)
    val sphere3dTooFast = Signal(false)
    /** Frames of a finished 3D spin, set while the ceiling and floor are being captured. */
    val sphere3dDir = Signal<String?>(null)
    private var lastMode = "hdr"

    val sphere = SphereCapture()

    val isQuadBayer = Signal(false)
    val quadBayerFrameCount = Signal(3)
    val quadBayerAlgorithm = Signal(QuadBayerAlgorithm.FULL_REMOSAIC)
    val quadBayerCaptureTrigger = Signal(0)
    val quadBayerPipeToHdr = Signal(false)
    val quadBayerPipeToNightSight = Signal(false)
    val quadBayerSaveDng = Signal(false)
    val quadBayerSmartSelection = Signal(false)

    val captureMode = Signal("hdr")

    companion object {
        val quadBayerFrameOptions = Signal(listOf(1 to "1", 2 to "2", 3 to "3"))
    }

    @OptIn(UnsafeModifier::class)
    override fun ElementWriter.CanAddTheme.render() {
        frame {
            reactive {
                clearChildren()
                if(displayOrientation()() == DisplayOrientation.Portrait) {

                    col {

                        load {
                            bracketCountStore().toIntOrNull()?.let { bracketCount.value = it }
                            evOffsetStore().toFloatOrNull()?.let { evOffset.value = it }
                        }



                        reactive {
                            when (captureMode()) {
                                "hdr" -> {
                                    isHdrMode.value = true; isNightSight.value = false; isFocusStacking.value =
                                        false; isSpatial.value = false
                                }

                                "single" -> {
                                    isHdrMode.value = false; isNightSight.value = false; isFocusStacking.value =
                                        false; isSpatial.value = false
                                }

                                "night" -> {
                                    isHdrMode.value = false; isNightSight.value = true; isFocusStacking.value =
                                        false; isSpatial.value = false
                                }

                                "focus" -> {
                                    isHdrMode.value = false; isNightSight.value = false; isFocusStacking.value =
                                        true; isSpatial.value = false
                                }

                                "spatial" -> {
                                    isHdrMode.value = false; isNightSight.value = false; isFocusStacking.value =
                                        false; isSpatial.value = true
                                }

                                "sphere3d" -> {
                                    isHdrMode.value = false; isNightSight.value = false; isFocusStacking.value =
                                        false; isSpatial.value = false; isQuadBayer.value = false
                                }

                                "sphere" -> {
                                    isHdrMode.value = false; isNightSight.value = false; isFocusStacking.value =
                                        false; isSpatial.value = false; isQuadBayer.value = false
                                }

                                "quadbayer" -> {
                                    isHdrMode.value = false; isNightSight.value = false; isFocusStacking.value =
                                        false; isSpatial.value = false; isQuadBayer.value = true
                                }
                            }
                        }

                        reactive {
                            val mode = captureMode()
                            if (mode != lastMode) {
                                lastMode = mode
                                sphere.reset()
                                sphere3dDir.value = null
                            }
                        }

                        reactive { isSphere3d.value = captureMode() == "sphere3d" }

                        reactive {
                            if (captureMode() != "quadbayer" && isQuadBayer()) {
                                isQuadBayer.value = false
                            }
                        }

                        expanding.frame {
                            cameraView(
                                shutterTrigger = shutterTrigger,
                                onImagesCaptured = { paths ->
                                    when {
                                        isHdrMode.value && paths.size > 1 -> GlobalNavigator.main.navigate(
                                            HdrProcessingPage(
                                                paths
                                            )
                                        )

                                        (captureMode.value == "sphere" || captureMode.value == "sphere3d") && paths.isNotEmpty() -> sphere.onImageSaved(paths.first())
                                    }
                                },
                                bracketCount = bracketCount,
                                evOffset = evOffset,
                                isHdrMode = isHdrMode,
                                cameraLens = cameraLens,
                                isNightSight = isNightSight,
                                nightSightFrameCount = nightSightFrameCount,
                                nightSightCaptureTrigger = nightSightCaptureTrigger,
                                onNightSightCaptured = { frames ->
                                    GlobalNavigator.main.navigate(NightSightPage(frames))
                                },
                                isFocusStacking = isFocusStacking,
                                focusStackFrameCount = focusStackFrameCount,
                                focusStackCaptureTrigger = focusStackCaptureTrigger,
                                onFocusStackCaptured = { frames ->
                                    GlobalNavigator.main.navigate(FocusStackPage(frames))
                                },
                                isSpatial = isSpatial,
                                spatialCaptureTrigger = spatialCaptureTrigger,
                                onSpatialCaptured = { frames ->
                                    GlobalNavigator.main.navigate(SpatialPage(frames))
                                },
                                isSphere3d = isSphere3d,
                                sphere3dTrigger = sphere3dTrigger,
                                sphere3dProgress = sphere3dProgress,
                                sphere3dTooFast = sphere3dTooFast,
                                onSphere3dCaptured = { dir, azimuth ->
                                    sphere3dDir.value = dir
                                    sphere.startPoleFill(azimuth)
                                },
                                onCameraLabels = { labels ->
                                    cameraLabels.value = labels.mapIndexed { idx, l -> idx to l }
                                },
                                onSphereOrientationUpdate = { sphere.currentOrientation.value = it },
                                onSphereFrameOrientation = sphere::onFrameOrientation,
                                sphereTargets = sphere.targets,
                                sphereFov = sphere.fov,
                                sphereAutoCapture = sphere.autoCapture,
                                sphereGhostFrames = sphere.ghostFrames,
                                isQuadBayer = isQuadBayer,
                                quadBayerFrameCount = quadBayerFrameCount,
                                quadBayerAlgorithm = quadBayerAlgorithm,
                                quadBayerCaptureTrigger = quadBayerCaptureTrigger,
                                quadBayerPipeToHdr = quadBayerPipeToHdr,
                                quadBayerPipeToNightSight = quadBayerPipeToNightSight,
                                quadBayerSaveDng = quadBayerSaveDng,
                                quadBayerSmartSelection = quadBayerSmartSelection,
                                onQuadBayerCaptured = { paths ->
                                    if (paths.isNotEmpty()) {
                                        when {
                                            quadBayerPipeToHdr.value ->
                                                GlobalNavigator.main.navigate(HdrProcessingPage(paths))

                                            quadBayerPipeToNightSight.value ->
                                                GlobalNavigator.main.navigate(NightSightPage(paths))

                                            else ->
                                                GlobalNavigator.main.navigate(GalleryPage())
                                        }
                                    }
                                },
                            )

                            shownWhen { isHdrMode() && !isNightSight() }.frame {
                                atTopEnd.card.padded.col {
                                    text { ::content { "${bracketCount()} shots" } }
                                    text { ::content { "±${evOffset().fmt()} EV" } }
                                }
                            }

                            shownWhen { isNightSight() }.frame {
                                atTopEnd.card.padded.col {
                                    text { ::content { "${nightSightFrameCount()} frames" } }
                                }
                            }

                            shownWhen { isFocusStacking() }.frame {
                                atTopEnd.card.padded.col {
                                    text { ::content { "${focusStackFrameCount()} focus steps" } }
                                }
                            }

                            shownWhen { isSphere3d() && sphere3dDir() == null }.frame {
                                atBottomStart.padded.card.padded.col {
                                    text {
                                        ::content {
                                            val p = sphere3dProgress()
                                            if (p == 0f) "Hold the phone upright at arm's length, press the shutter and turn slowly in a full circle"
                                            else "${(p * 100).roundToInt()}% — keep turning"
                                        }
                                    }
                                    shownWhen { sphere3dTooFast() }.text("Slow down")
                                }
                            }

                            shownWhen { sphere3dDir() != null }.frame {
                                atBottomStart.padded.card.padded.col {
                                    text("Now the ceiling and floor")
                                    text { ::content { sphere.hint(sphere.currentOrientation().first, sphere.currentOrientation().second) } }
                                    text { ::content { sphere.targets().let { t -> "${t.count { it.captured }} / ${t.size} covered" } } }
                                    row {
                                        toggleButton { text("Auto"); checked bind sphere.autoCapture }
                                        important.button {
                                            text("Finish")
                                            onClick {
                                                val dir = sphere3dDir.value ?: return@onClick
                                                sphere3dDir.value = null
                                                sphere.reset()
                                                GlobalNavigator.main.navigate(Sphere3dPage(dir))
                                            }
                                        }
                                    }
                                }
                            }

                            shownWhen { isSpatial() }.frame {
                                atTopEnd.card.padded.col {
                                    text("Stereo pair")
                                }
                            }

                            // ── Sphere guidance overlay ────────────────────────────────
                            shownWhen { captureMode() == "sphere" }.frame {
                                atBottomStart.padded.card.padded.col {
                                    text { ::content { sphere.hint(sphere.currentOrientation().first, sphere.currentOrientation().second) } }
                                    subtext("Keep the camera lens in one spot: tilt the phone and step your feet around it")
                                    text { ::content { sphere.targets().let { t -> "${t.count { it.captured }} / ${t.size} covered" } } }
                                    row {
                                        toggleButton { text("Auto"); checked bind sphere.autoCapture }
                                        button {
                                            text("Restart")
                                            onClick { sphere.reset() }
                                        }
                                    }
                                }
                            }

                            // ── Quad Bayer controls overlay ─────────────────────────────
                            shownWhen { captureMode() == "quadbayer" }.frame {
                                atTopEnd.card.padded.col {
                                    text("Algorithm:")
                                    QuadBayerAlgorithm.entries.forEach { algo ->
                                        toggleButton {
                                            text(algo.label)
                                            checked bind quadBayerAlgorithm.equalTo(algo)
                                        }
                                    }
                                    text("Frames:")
                                    row {
                                        forEach(quadBayerFrameOptions) { (v, label) ->
                                            toggleButton {
                                                text(label)
                                                checked bind quadBayerFrameCount.equalTo(v)
                                            }
                                        }
                                    }
                                    row {
                                        toggleButton {
                                            text("Pipe → HDR")
                                            checked bind quadBayerPipeToHdr
                                        }
                                        toggleButton {
                                            text("Pipe → Night")
                                            checked bind quadBayerPipeToNightSight
                                        }
                                    }
                                    row {
                                        toggleButton {
                                            text("Save DNG")
                                            checked bind quadBayerSaveDng
                                        }
                                        toggleButton {
                                            text("Smart Select")
                                            checked bind quadBayerSmartSelection
                                        }
                                    }
                                    reactive {
                                        val pipeHdr = quadBayerPipeToHdr()
                                        val pipeNight = quadBayerPipeToNightSight()
                                        if (pipeHdr && pipeNight) {
                                            quadBayerPipeToNightSight.value = false
                                        }
                                    }
                                }
                            }
                        }



                        val modes = listOf(
                            "hdr" to "HDR",
                            "single" to "Photo",
                            "night" to "Night",
                            "focus" to "Focus",
                            "spatial" to "Spatial",
                            "sphere3d" to "3D Sphere",
                            "sphere" to "Sphere",
                            "quadbayer" to "Quad"
                        )
                        val itemWidth = 5.rem
                        val itemGap = 0.5.rem
                        lateinit var scroll: ScrollingBehaviors

// Bookend width is computed reactively per-element (dynamicSizeConstraints) so window resizes
// update the spacers without tearing down this whole tree.

                        scrolling(horizontal = true, vertical = false) {
                            scroll = this
                            showScrollBars = false
                            this.snapToElements = Pair(Align.Center, Align.Center)
                            this.scrollSnapStop = true
                        }.row {


                            // 1. Static Start Bookend
                            dynamicSizeConstraints { SizeConstraints(width = AppState.windowInfo().width / 2 - itemWidth / 2 - itemGap) }.space()

                            // 2. The Mode Buttons
                            modes.forEachIndexed { index, (mode, label) ->
                                sizeConstraints(width = itemWidth).button {

                                    applyDynamicTheme {
                                        if (captureMode() == mode) SelectedSemantic else UnselectedSemantic
                                    }

                                    text(label)
                                }
                            }

                            // 3. Static End Bookend
                            dynamicSizeConstraints { SizeConstraints(width = AppState.windowInfo().width / 2 - itemWidth / 2 - itemGap) }.space()
                        }

// 4. The Master State Listener
                        reactive {
                            val currentLeft = scroll.viewport().left
                            val stepPx = itemWidth.px + itemGap.px

                            if (stepPx > 0.0) {
                                val closestIndex = (currentLeft / stepPx).roundToInt().coerceIn(0, modes.size - 1)
                                val centeredMode = modes[closestIndex].first


                                // Because we removed the instant update from onClick, THIS is now the only
                                // thing that updates your app state, ensuring it never fights the animation!
                                if (captureMode.value != centeredMode) {
                                    captureMode.value = centeredMode
                                    performHapticFeedback()
                                }
                            }
                        }


                        // ── Bottom Controls ────────────────────────────────────────────
                        padded.row {
                            button {
                                icon(Icon.upload, "Open images")
                                onClick {
                                    launch {
                                        val files = context.requestFiles(listOf("image/*"))
                                        if (files.isNotEmpty()) {
                                            val paths = copyFileReferencesToPaths(files)
                                            if (paths.isNotEmpty()) {
                                                GlobalNavigator.main.navigate(HdrProcessingPage(paths))
                                            }
                                        }
                                    }
                                }
                            }

                            centered.expanding.important.button {
                                icon(Icon.add, "Capture")
                                onClick {
                                    when {
                                        isNightSight.value -> nightSightCaptureTrigger.value += 1
                                        isFocusStacking.value -> focusStackCaptureTrigger.value += 1
                                        isSpatial.value -> spatialCaptureTrigger.value += 1
                                        isSphere3d.value -> sphere3dTrigger.value += 1
                                        isQuadBayer.value -> quadBayerCaptureTrigger.value += 1
                                        else -> shutterTrigger.value += 1
                                    }
                                }
                            }

                            button {
                                icon(Icon.list, "Gallery")
                                onClick { GlobalNavigator.main.navigate(GalleryPage()) }
                            }
                        }

                        shownWhen { captureMode() == "sphere" && sphere.frames().size >= 2 }.frame {
                            padded.important.button {
                                text { ::content { "Stitch ${sphere.frames().size} frames" } }
                                onClick {
                                    GlobalNavigator.main.navigate(
                                        PhotoSpherePage(
                                            frames = sphere.frames.value,
                                            orientations = sphere.orientations.toList()
                                        )
                                    )
                                }
                            }
                        }

                        padded.row {
                            text("Lens:")
                            forEach(cameraLabels) { (idx, label) ->
                                toggleButton {
                                    text(label); checked bind cameraLens.equalTo(idx)
                                }
                            }
                        }
                    }
                }
                else {
                    row {
                        load {
                            bracketCountStore().toIntOrNull()?.let { bracketCount.value = it }
                            evOffsetStore().toFloatOrNull()?.let { evOffset.value = it }
                        }



                        reactive {
                            when (captureMode()) {
                                "hdr" -> {
                                    isHdrMode.value = true; isNightSight.value = false; isFocusStacking.value =
                                        false; isSpatial.value = false
                                }

                                "single" -> {
                                    isHdrMode.value = false; isNightSight.value = false; isFocusStacking.value =
                                        false; isSpatial.value = false
                                }

                                "night" -> {
                                    isHdrMode.value = false; isNightSight.value = true; isFocusStacking.value =
                                        false; isSpatial.value = false
                                }

                                "focus" -> {
                                    isHdrMode.value = false; isNightSight.value = false; isFocusStacking.value =
                                        true; isSpatial.value = false
                                }

                                "spatial" -> {
                                    isHdrMode.value = false; isNightSight.value = false; isFocusStacking.value =
                                        false; isSpatial.value = true
                                }

                                "sphere3d" -> {
                                    isHdrMode.value = false; isNightSight.value = false; isFocusStacking.value =
                                        false; isSpatial.value = false; isQuadBayer.value = false
                                }

                                "sphere" -> {
                                    isHdrMode.value = false; isNightSight.value = false; isFocusStacking.value =
                                        false; isSpatial.value = false; isQuadBayer.value = false
                                }

                                "quadbayer" -> {
                                    isHdrMode.value = false; isNightSight.value = false; isFocusStacking.value =
                                        false; isSpatial.value = false; isQuadBayer.value = true
                                }
                            }
                        }

                        reactive {
                            val mode = captureMode()
                            if (mode != lastMode) {
                                lastMode = mode
                                sphere.reset()
                                sphere3dDir.value = null
                            }
                        }

                        reactive { isSphere3d.value = captureMode() == "sphere3d" }

                        reactive {
                            if (captureMode() != "quadbayer" && isQuadBayer()) {
                                isQuadBayer.value = false
                            }
                        }

                        expanding.frame {
                            cameraView(
                                shutterTrigger = shutterTrigger,
                                onImagesCaptured = { paths ->
                                    when {
                                        isHdrMode.value && paths.size > 1 -> GlobalNavigator.main.navigate(
                                            HdrProcessingPage(
                                                paths
                                            )
                                        )

                                        (captureMode.value == "sphere" || captureMode.value == "sphere3d") && paths.isNotEmpty() -> sphere.onImageSaved(paths.first())
                                    }
                                },
                                bracketCount = bracketCount,
                                evOffset = evOffset,
                                isHdrMode = isHdrMode,
                                cameraLens = cameraLens,
                                isNightSight = isNightSight,
                                nightSightFrameCount = nightSightFrameCount,
                                nightSightCaptureTrigger = nightSightCaptureTrigger,
                                onNightSightCaptured = { frames ->
                                    GlobalNavigator.main.navigate(NightSightPage(frames))
                                },
                                isFocusStacking = isFocusStacking,
                                focusStackFrameCount = focusStackFrameCount,
                                focusStackCaptureTrigger = focusStackCaptureTrigger,
                                onFocusStackCaptured = { frames ->
                                    GlobalNavigator.main.navigate(FocusStackPage(frames))
                                },
                                isSpatial = isSpatial,
                                spatialCaptureTrigger = spatialCaptureTrigger,
                                onSpatialCaptured = { frames ->
                                    GlobalNavigator.main.navigate(SpatialPage(frames))
                                },
                                isSphere3d = isSphere3d,
                                sphere3dTrigger = sphere3dTrigger,
                                sphere3dProgress = sphere3dProgress,
                                sphere3dTooFast = sphere3dTooFast,
                                onSphere3dCaptured = { dir, azimuth ->
                                    sphere3dDir.value = dir
                                    sphere.startPoleFill(azimuth)
                                },
                                onCameraLabels = { labels ->
                                    cameraLabels.value = labels.mapIndexed { idx, l -> idx to l }
                                },
                                onSphereOrientationUpdate = { sphere.currentOrientation.value = it },
                                onSphereFrameOrientation = sphere::onFrameOrientation,
                                sphereTargets = sphere.targets,
                                sphereFov = sphere.fov,
                                sphereAutoCapture = sphere.autoCapture,
                                sphereGhostFrames = sphere.ghostFrames,
                                isQuadBayer = isQuadBayer,
                                quadBayerFrameCount = quadBayerFrameCount,
                                quadBayerAlgorithm = quadBayerAlgorithm,
                                quadBayerCaptureTrigger = quadBayerCaptureTrigger,
                                quadBayerPipeToHdr = quadBayerPipeToHdr,
                                quadBayerPipeToNightSight = quadBayerPipeToNightSight,
                                quadBayerSaveDng = quadBayerSaveDng,
                                quadBayerSmartSelection = quadBayerSmartSelection,
                                onQuadBayerCaptured = { paths ->
                                    if (paths.isNotEmpty()) {
                                        when {
                                            quadBayerPipeToHdr.value ->
                                                GlobalNavigator.main.navigate(HdrProcessingPage(paths))

                                            quadBayerPipeToNightSight.value ->
                                                GlobalNavigator.main.navigate(NightSightPage(paths))

                                            else ->
                                                GlobalNavigator.main.navigate(GalleryPage())
                                        }
                                    }
                                },
                            )

                            shownWhen { isHdrMode() && !isNightSight() }.frame {
                                atTopEnd.card.padded.col {
                                    text { ::content { "${bracketCount()} shots" } }
                                    text { ::content { "±${evOffset().fmt()} EV" } }
                                }
                            }

                            shownWhen { isNightSight() }.frame {
                                atTopEnd.card.padded.col {
                                    text { ::content { "${nightSightFrameCount()} frames" } }
                                }
                            }

                            shownWhen { isFocusStacking() }.frame {
                                atTopEnd.card.padded.col {
                                    text { ::content { "${focusStackFrameCount()} focus steps" } }
                                }
                            }

                            shownWhen { isSphere3d() && sphere3dDir() == null }.frame {
                                atBottomStart.padded.card.padded.col {
                                    text {
                                        ::content {
                                            val p = sphere3dProgress()
                                            if (p == 0f) "Hold the phone upright at arm's length, press the shutter and turn slowly in a full circle"
                                            else "${(p * 100).roundToInt()}% — keep turning"
                                        }
                                    }
                                    shownWhen { sphere3dTooFast() }.text("Slow down")
                                }
                            }

                            shownWhen { sphere3dDir() != null }.frame {
                                atBottomStart.padded.card.padded.col {
                                    text("Now the ceiling and floor")
                                    text { ::content { sphere.hint(sphere.currentOrientation().first, sphere.currentOrientation().second) } }
                                    text { ::content { sphere.targets().let { t -> "${t.count { it.captured }} / ${t.size} covered" } } }
                                    row {
                                        toggleButton { text("Auto"); checked bind sphere.autoCapture }
                                        important.button {
                                            text("Finish")
                                            onClick {
                                                val dir = sphere3dDir.value ?: return@onClick
                                                sphere3dDir.value = null
                                                sphere.reset()
                                                GlobalNavigator.main.navigate(Sphere3dPage(dir))
                                            }
                                        }
                                    }
                                }
                            }

                            shownWhen { isSpatial() }.frame {
                                atTopEnd.card.padded.col {
                                    text("Stereo pair")
                                }
                            }

                            // ── Sphere guidance overlay ────────────────────────────────
                            shownWhen { captureMode() == "sphere" }.frame {
                                atBottomStart.padded.card.padded.col {
                                    text { ::content { sphere.hint(sphere.currentOrientation().first, sphere.currentOrientation().second) } }
                                    subtext("Keep the camera lens in one spot: tilt the phone and step your feet around it")
                                    text { ::content { sphere.targets().let { t -> "${t.count { it.captured }} / ${t.size} covered" } } }
                                    row {
                                        toggleButton { text("Auto"); checked bind sphere.autoCapture }
                                        button {
                                            text("Restart")
                                            onClick { sphere.reset() }
                                        }
                                    }
                                }
                            }

                            // ── Quad Bayer controls overlay ─────────────────────────────
                            shownWhen { captureMode() == "quadbayer" }.frame {
                                atTopEnd.card.padded.col {
                                    text("Algorithm:")
                                    QuadBayerAlgorithm.entries.forEach { algo ->
                                        toggleButton {
                                            text(algo.label)
                                            checked bind quadBayerAlgorithm.equalTo(algo)
                                        }
                                    }
                                    text("Frames:")
                                    row {
                                        forEach(quadBayerFrameOptions) { (v, label) ->
                                            toggleButton {
                                                text(label)
                                                checked bind quadBayerFrameCount.equalTo(v)
                                            }
                                        }
                                    }
                                    row {
                                        toggleButton {
                                            text("Pipe → HDR")
                                            checked bind quadBayerPipeToHdr
                                        }
                                        toggleButton {
                                            text("Pipe → Night")
                                            checked bind quadBayerPipeToNightSight
                                        }
                                    }
                                    row {
                                        toggleButton {
                                            text("Save DNG")
                                            checked bind quadBayerSaveDng
                                        }
                                        toggleButton {
                                            text("Smart Select")
                                            checked bind quadBayerSmartSelection
                                        }
                                    }
                                    reactive {
                                        val pipeHdr = quadBayerPipeToHdr()
                                        val pipeNight = quadBayerPipeToNightSight()
                                        if (pipeHdr && pipeNight) {
                                            quadBayerPipeToNightSight.value = false
                                        }
                                    }
                                }
                            }
                        }

                        scrollingHorizontally.row {
                            listOf(
                                "hdr" to "HDR",
                                "single" to "Photo",
                                "night" to "Night",
                                "focus" to "Focus",
                                "spatial" to "Spatial",
                                "sphere3d" to "3D Sphere",
                                "sphere" to "Sphere",
                                "quadbayer" to "Quad"
                            ).forEach { (mode, label) ->
                                toggleButton {
                                    text(label); checked bind captureMode.equalTo(mode)
                                }
                            }
                        }

                        // ── Bottom Controls ────────────────────────────────────────────
                        padded.row {
                            button {
                                icon(Icon.upload, "Open images")
                                onClick {
                                    launch {
                                        val files = context.requestFiles(listOf("image/*"))
                                        if (files.isNotEmpty()) {
                                            val paths = copyFileReferencesToPaths(files)
                                            if (paths.isNotEmpty()) {
                                                GlobalNavigator.main.navigate(HdrProcessingPage(paths))
                                            }
                                        }
                                    }
                                }
                            }

                            centered.expanding.important.button {
                                icon(Icon.add, "Capture")
                                onClick {
                                    when {
                                        isNightSight.value -> nightSightCaptureTrigger.value += 1
                                        isFocusStacking.value -> focusStackCaptureTrigger.value += 1
                                        isSpatial.value -> spatialCaptureTrigger.value += 1
                                        isSphere3d.value -> sphere3dTrigger.value += 1
                                        isQuadBayer.value -> quadBayerCaptureTrigger.value += 1
                                        else -> shutterTrigger.value += 1
                                    }
                                }
                            }

                            button {
                                icon(Icon.list, "Gallery")
                                onClick { GlobalNavigator.main.navigate(GalleryPage()) }
                            }
                        }

                        shownWhen { captureMode() == "sphere" && sphere.frames().size >= 2 }.frame {
                            padded.important.button {
                                text { ::content { "Stitch ${sphere.frames().size} frames" } }
                                onClick {
                                    GlobalNavigator.main.navigate(
                                        PhotoSpherePage(
                                            frames = sphere.frames.value,
                                            orientations = sphere.orientations.toList()
                                        )
                                    )
                                }
                            }
                        }

                        padded.row {
                            text("Lens:")
                            forEach(cameraLabels) { (idx, label) ->
                                toggleButton {
                                    text(label); checked bind cameraLens.equalTo(idx)
                                }
                            }
                        }
                    }
                }
                atTopEnd.button {
                    icon(Icon.settings, "Settings")
                    onClick { context.mainPageNavigator.navigate(SettingsPage()) }
                }
            }
        }
    }
}
