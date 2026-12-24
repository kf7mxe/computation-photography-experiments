package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.FullscreenPage
import com.kf7mxe.prescent.GlobalNavigator
import com.kf7mxe.prescent.bracketCountStore
import com.kf7mxe.prescent.evOffsetStore
import com.kf7mxe.prescent.fullResStore
import com.kf7mxe.prescent.captureModeStore
import com.kf7mxe.prescent.nightKindStore
import com.kf7mxe.prescent.depthKindStore
import com.kf7mxe.prescent.sphereKindStore
import com.kf7mxe.prescent.nightFramesStore
import com.kf7mxe.prescent.focusStepsStore
import com.kf7mxe.prescent.gridStore
import com.kf7mxe.prescent.timerStore
import com.kf7mxe.prescent.histogramStore
import com.kf7mxe.prescent.zebrasStore
import com.kf7mxe.prescent.photoRawStore
import com.kf7mxe.prescent.photoProStore
import com.kf7mxe.prescent.tourSeenStore
import com.kf7mxe.prescent.utils.openAppSettings
import com.kf7mxe.prescent.utils.playShutterSound
import com.lightningkite.reactive.context.ReactiveContext
import com.kf7mxe.prescent.quadAlgorithmStore
import com.kf7mxe.prescent.quadFramesStore
import com.kf7mxe.prescent.quadSaveDngStore
import com.kf7mxe.prescent.quadSmartSelectStore
import com.kf7mxe.prescent.utils.copyFileReferencesToPaths
import com.kf7mxe.prescent.utils.deviceRotation
import com.kf7mxe.prescent.utils.performHapticFeedback
import com.kf7mxe.prescent.utils.fmt
import com.lightningkite.kiteui.*
import com.lightningkite.kiteui.models.*
import com.lightningkite.kiteui.navigation.Page
import com.lightningkite.kiteui.navigation.mainPageNavigator
import com.lightningkite.kiteui.reactive.AppState
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.kiteui.views.l2.dialog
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
    val cameraLabels = Signal(listOf(0 to "1×", 1 to "Front"))
    /** One choice in the lens pill: a camera, plus Photo's digital zoom on it. */
    data class LensChoice(val label: String, val lens: Int, val zoom: Float)
    val lensChoices = Signal(emptyList<LensChoice>())

    val isNightSight = Signal(false)
    val nightSightFrameCount = Signal(8)
    val nightSightCaptureTrigger = Signal(0)

    val isFocusStacking = Signal(false)
    val focusStackFrameCount = Signal(6)
    val focusStackCaptureTrigger = Signal(0)

    val isSpatial = Signal(false)
    val spatialHint = Signal<String?>(null)
    val spatialCaptureTrigger = Signal(0)

    val isSphere3d = Signal(false)
    val sphere3dTrigger = Signal(0)
    val sphere3dProgress = Signal(0f)
    val sphere3dTooFast = Signal(false)
    /** Frames of a finished 3D spin, set while the ceiling and floor are being captured. */
    val sphere3dDir = Signal<String?>(null)
    private var lastMode = "hdr"
    /** Whether the selected mode's hint is showing; it shows for a few seconds after each mode change. */
    val hintShown = Signal(true)
    // Claude: until the saved choices are read, the defaults must not overwrite them
    private var settingsLoaded = false
    /** Self-timer delay in seconds, `0` for none. */
    val timerSeconds = Signal(0)
    /** Seconds left on a running self-timer, `0` when none is running. */
    val countdown = Signal(0)
    /** Briefly true after each shot, to dim the preview like a shutter. */
    val shutterFlash = Signal(false)
    /** Whether the frame-count steppers under the mode's info card are open. */
    val showCounts = Signal(false)

    val sphere = SphereCapture()

    val isQuadBayer = Signal(false)
    val quadBayerFrameCount = Signal(3)
    val quadBayerAlgorithm = Signal(QuadBayerAlgorithm.FULL_REMOSAIC)
    val quadBayerCaptureTrigger = Signal(0)
    /** Whether Photo, HDR and Night shoot full-resolution RAW frames from the Quad Bayer sensor. */
    val fullRes = Signal(false)
    val quadBayerPipeToHdr = Signal(false)
    val quadBayerPipeToNightSight = Signal(false)
    val quadBayerSaveDng = Signal(false)
    val quadBayerSmartSelection = Signal(false)

    /** The mode picked in the carousel. */
    val captureMode = Signal("hdr")
    /** Night's sub-mode: `night` (handheld), `astro`, `startrail` or `composite`. */
    val nightKind = Signal("night")
    /** Depth's sub-mode: `focus` (focus sweep) or `spatial` (two lenses). */
    val depthKind = Signal("focus")
    /** Sphere's sub-mode: `sphere` (flat photo sphere) or `sphere3d`. */
    val sphereKind = Signal("sphere")
    /** The mode actually shooting: [captureMode], with Night and Sphere replaced by their sub-modes. */
    val activeMode = Signal("hdr")

    val nightSky = NightSkyCapture()
    val photo = PhotoOptions()
    val extra = ExtraCapture { mode, paths ->
        if (paths.isNotEmpty()) GlobalNavigator.main.navigate(ExtraProcessingPage(mode, paths))
    }
    val pro = ProControls()
    /** Whether Photo mode also saves a DNG of each shot. */
    val photoRaw = Signal(false)
    /** Timelapse's sub-mode: `timelapse` (tripod) or `hyperlapse` (walking). */
    val timelapseKind = Signal("timelapse")
    val timelapse = TimelapseCapture { frames, hyperlapse -> GlobalNavigator.main.navigate(TimelapsePage(frames, hyperlapse)) }

    @OptIn(UnsafeModifier::class)
    override fun ElementWriter.CanAddTheme.render() {
        // Claude: the page stays portrait (Android locks it while the camera is open); only the icons turn upright
        val modes = listOf(
            "hdr" to "HDR",
            "single" to "Photo",
            "night" to "Night",
            "depth" to "Depth",
            "sphere" to "Sphere",
            "longexp" to "Long Exp",
            "magnify" to "Magnify",
            "timelapse" to "Timelapse",
        )
        val itemWidth = 5.rem
        val itemGap = 0.5.rem
        lateinit var scroll: ScrollingBehaviors

        /** Scrolls the carousel to [mode], which then becomes [captureMode]. */
        fun scrollToMode(mode: String) {
            val index = modes.indexOfFirst { it.first == mode }
            if (index >= 0) scroll.scrollTo(index * (itemWidth.px + itemGap.px), 0.0, false)
        }

        /** Takes the photo, or starts or stops the capture, for the current mode. */
        fun fire() {
            when {
                nightSky.active.value -> nightSky.running.value = !nightSky.running.value
                timelapse.active.value -> timelapse.running.value = !timelapse.running.value
                isQuadBayer.value -> quadBayerCaptureTrigger.value += 1
                isNightSight.value -> nightSightCaptureTrigger.value += 1
                isFocusStacking.value -> focusStackCaptureTrigger.value += 1
                isSpatial.value -> spatialCaptureTrigger.value += 1
                isSphere3d.value -> sphere3dTrigger.value += 1
                extra.mode.value != null -> extra.trigger.value += 1
                photo.active.value -> photo.trigger.value += 1
                else -> shutterTrigger.value += 1
            }
            performHapticFeedback()
            playShutterSound()
            shutterFlash.value = true
        }

        /** Handles the shutter button or a volume button: runs the self-timer first, or cancels a running one. */
        fun ElementWriter.press() {
            if (countdown.value > 0) { countdown.value = 0; return }
            // Claude: stopping a running night-sky capture shouldn't wait for the timer
            if (timerSeconds.value == 0 || nightSky.running.value || timelapse.running.value) return fire()
            countdown.value = timerSeconds.value
            launch {
                while (countdown.value > 0) {
                    delay(1000)
                    if (countdown.value == 0) return@launch
                    countdown.value -= 1
                }
                fire()
            }
        }

        col {
            load {
                bracketCountStore().toIntOrNull()?.let { bracketCount.value = it }
                evOffsetStore().toFloatOrNull()?.let { evOffset.value = it }
                fullRes.value = fullResStore().toBoolean()
                quadBayerAlgorithm.value = QuadBayerAlgorithm.entries.firstOrNull { it.name == quadAlgorithmStore() } ?: QuadBayerAlgorithm.FULL_REMOSAIC
                quadBayerFrameCount.value = quadFramesStore().toIntOrNull() ?: 3
                quadBayerSaveDng.value = quadSaveDngStore().toBoolean()
                quadBayerSmartSelection.value = quadSmartSelectStore().toBoolean()
                nightKind.value = nightKindStore()
                depthKind.value = depthKindStore()
                sphereKind.value = sphereKindStore()
                nightSightFrameCount.value = nightFramesStore().toIntOrNull() ?: 8
                focusStackFrameCount.value = focusStepsStore().toIntOrNull() ?: 6
                showGrid.value = gridStore().toBoolean()
                timerSeconds.value = timerStore().toIntOrNull() ?: 0
                showHistogram.value = histogramStore().toBoolean()
                showZebras.value = zebrasStore().toBoolean()
                photoRaw.value = photoRawStore().toBoolean()
                pro.on.value = photoProStore().toBoolean()
                if (tourSeenStore() != "true") {
                    tourSeenStore.value = "true"
                    context.dialog { close -> tour(close) }
                }
                val savedMode = captureModeStore()
                settingsLoaded = true
                // Claude: the carousel's scroll position decides the mode, so the saved mode is restored by scrolling;
                // the wait lets the carousel lay out first
                // Claude: a launch request picks the mode itself
                if (savedMode != modes.first().first && launchMode.value == null && !captureRequested.value) {
                    delay(300)
                    scrollToMode(savedMode)
                }
            }
            reactive {
                val saved = listOf(
                    fullResStore to fullRes().toString(), nightKindStore to nightKind(), depthKindStore to depthKind(),
                    sphereKindStore to sphereKind(), bracketCountStore to bracketCount().toString(),
                    evOffsetStore to evOffset().toString(), nightFramesStore to nightSightFrameCount().toString(),
                    focusStepsStore to focusStackFrameCount().toString(), timerStore to timerSeconds().toString(),
                    captureModeStore to captureMode(), photoRawStore to photoRaw().toString(),
                    photoProStore to pro.on().toString(),
                )
                if (settingsLoaded) saved.forEach { (store, value) -> store.value = value }
            }

            reactive {
                val labels = cameraLabels()
                val main = labels.firstOrNull { it.second == "1×" }?.first ?: 0
                val lenses = labels.filter { it.second.endsWith("×") }.map { LensChoice(it.second, it.first, 1f) }
                // Claude: Photo adds super-res digital zoom wherever no lens already gives that zoom
                val digital = if (!photo.active()) emptyList()
                    else listOf(2f, 4f).map { LensChoice("${it.toInt()}×", main, it) }.filter { d -> lenses.none { it.label == d.label } }
                lensChoices.value = (lenses + digital).sortedBy { it.label.dropLast(1).toFloatOrNull() ?: 1f }
            }

            reactive {
                activeMode.value = when (captureMode()) {
                    "night" -> nightKind()
                    "sphere" -> sphereKind()
                    "depth" -> depthKind()
                    "timelapse" -> timelapseKind()
                    else -> captureMode()
                }
            }

            reactive {
                val mode = activeMode()
                isHdrMode.value = mode == "hdr"
                isNightSight.value = mode == "night"
                isFocusStacking.value = mode == "focus"
                isSpatial.value = mode == "spatial"
                isQuadBayer.value = fullRes() && mode in listOf("single", "hdr", "night") && !captureRequested()
                quadBayerPipeToHdr.value = mode == "hdr"
                quadBayerPipeToNightSight.value = mode == "night"
                isSphere3d.value = mode == "sphere3d"
                photo.active.value = mode == "single"
                extra.mode.value = ExtraMode.entries.firstOrNull { it.key == mode }
                timelapse.active.value = mode == "timelapse" || mode == "hyperlapse"
                timelapse.hyperlapse.value = mode == "hyperlapse"
                if (!timelapse.active.value) timelapse.running.value = false
            }

            reactive {
                val mode = activeMode()
                if (mode != lastMode) {
                    lastMode = mode
                    sphere.reset()
                    sphere3dDir.value = null
                }
                hintShown.value = true
                launch {
                    delay(4000)
                    if (activeMode.value == mode) hintShown.value = false
                }
            }

            reactive {
                nightSky.running.value = false
                nightSky.active.value = activeMode() in listOf("startrail", "astro", "composite")
                nightSky.astro.value = activeMode() == "astro"
                nightSky.composite.value = activeMode() == "composite"
                if (nightSky.composite.value) { nightSky.exposureSeconds.value = 1f; nightSky.iso.value = 200f }
            }

            reactive {
                if (!shutterFlash()) return@reactive
                launch { delay(120); shutterFlash.value = false }
            }

            var volumeInitial = true
            reactive {
                volumeShutterPresses()
                if (volumeInitial) { volumeInitial = false; return@reactive }
                press()
            }

            reactive {
                if (!exposureSliderShown()) return@reactive
                val bias = exposureBias()
                launch {
                    delay(4000)
                    if (exposureBias.value == bias) exposureSliderShown.value = false
                }
            }

            reactive {
                val message = cameraMessage() ?: return@reactive
                launch {
                    delay(3000)
                    if (cameraMessage.value == message) cameraMessage.value = null
                }
            }

            // ── Top bar ────────────────────────────────────────────────────
            padded.row {
                shownWhen { !captureRequested() }.upright.button {
                    icon(Icon.list, "Gallery")
                    onClick { GlobalNavigator.main.navigate(GalleryPage()) }
                }
                shownWhen { photo.active() }.upright.toggleButton {
                    icon(flashIcon, "Flash")
                    checked bind photo.flash
                }
                expanding.space()
                backgroundJobsChip()
                shownWhen { activeMode() in listOf("single", "hdr", "night") }.upright.toggleButton {
                    text("Full-res")
                    checked bind fullRes
                }
                upright.toggleButton {
                    icon(Icon.info, "About this mode")
                    checked bind hintShown
                }
                upright.button {
                    text { ::content { if (timerSeconds() == 0) "⏱" else "⏱ ${timerSeconds()}s" } }
                    onClick {
                        timerSeconds.value = when (timerSeconds.value) { 0 -> 3; 3 -> 10; else -> 0 }
                    }
                }
                upright.button {
                    icon(Icon.settings, "Settings")
                    onClick { context.mainPageNavigator.navigate(SettingsPage()) }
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

                            captureMode.value == "sphere" && paths.isNotEmpty() -> sphere.onImageSaved(paths.first())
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
                    spatialHint = spatialHint,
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
                    nightSky = nightSky,
                    extra = extra,
                    photo = photo,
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

                                // Claude: Photo saves straight to the gallery, so the thumbnail fills in
                                else -> {}
                            }
                        }
                    },
                    pro = pro,
                    timelapse = timelapse,
                    photoRaw = photoRaw,
                )

                shownWhen { isQuadBayer() }.frame {
                    atTopEnd.overlayCard.padded.col {
                        text("Full-res")
                        text { ::content { if (isHdrMode()) "3 × ${quadBayerFrameCount()} RAW frames" else "${quadBayerFrameCount()} RAW frames" } }
                    }
                }

                shownWhen { isHdrMode() && !isQuadBayer() }.frame {
                    atTopEnd.padded.overlayCard.col {
                        button {
                            col {
                                text { ::content { "${bracketCount()} shots" } }
                                text { ::content { "±${evOffset().fmt()} EV" } }
                            }
                            onClick { showCounts.value = !showCounts.value }
                        }
                        shownWhen { showCounts() }.col {
                            stepper({ "${bracketCount()} shots" }) { bracketCount.value = (bracketCount.value + it).coerceIn(2, 9) }
                            stepper({ "±${evOffset().fmt()} EV" }) { evOffset.value = (evOffset.value + it * 0.5f).coerceIn(0.5f, 4f) }
                        }
                    }
                }

                shownWhen { isNightSight() && !isQuadBayer() }.frame {
                    atTopEnd.padded.overlayCard.col {
                        button {
                            text { ::content { "${nightSightFrameCount()} frames" } }
                            onClick { showCounts.value = !showCounts.value }
                        }
                        shownWhen { showCounts() }.stepper({ "${nightSightFrameCount()} frames" }) {
                            nightSightFrameCount.value = (nightSightFrameCount.value + it * 2).coerceIn(4, 16)
                        }
                    }
                }

                shownWhen { isFocusStacking() }.frame {
                    atTopEnd.padded.overlayCard.col {
                        button {
                            text { ::content { "${focusStackFrameCount()} focus steps" } }
                            onClick { showCounts.value = !showCounts.value }
                        }
                        shownWhen { showCounts() }.stepper({ "${focusStackFrameCount()} steps" }) {
                            focusStackFrameCount.value = (focusStackFrameCount.value + it).coerceIn(3, 12)
                        }
                    }
                }

                shownWhen { isSphere3d() && sphere3dDir() == null }.frame {
                    atBottomStart.padded.overlayCard.padded.col {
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
                    atBottomStart.padded.overlayCard.padded.col {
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
                    atTopEnd.overlayCard.padded.col {
                        text("Stereo pair")
                        subtext { ::content { spatialHint() ?: "" } }
                    }
                }

                // ── Sphere guidance overlay ────────────────────────────────
                shownWhen { activeMode() == "sphere" }.frame {
                    atBottomStart.padded.overlayCard.padded.col {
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

                shownWhen { nightSky.active() }.frame {
                    atTopEnd.padded.nightSkyPanel(nightSky)
                }

                shownWhen { extra.mode() == ExtraMode.LongExposure || extra.status() != null }.frame {
                    atTopEnd.padded.extraPanel(extra)
                }

                shownWhen { photo.active() && photo.findPages() && photo.pageFound() }.frame {
                    atTopEnd.padded.photoPanel(photo)
                }

                shownWhen { timelapse.active() }.frame {
                    atTopEnd.padded.timelapsePanel(timelapse)
                }

                shownWhen { photo.active() && pro.on() }.frame {
                    atBottom.padded.proPanel(pro)
                }

                // Claude: Pro's panel takes the same spot, and manual exposure ignores the bias anyway
                shownWhen { exposureSliderShown() && !(photo.active() && pro.on()) }.frame {
                    atBottom.padded.overlayCard.row {
                        centered.text { ::content { "☀ ${if (exposureBias() > 0f) "+" else ""}${exposureBias().fmt()}" } }
                        expanding.slider {
                            range(-2f, 2f, 0.1f)
                            value bind exposureBias
                        }
                        tickEvery(exposureBias, 1f)
                        button {
                            text("Reset")
                            onClick { exposureBias.value = 0f }
                        }
                    }
                }

                shownWhen { shutterFlash() }.themed(ThemeDerivation { it.copy(id = "shutterFlash", background = Color.black).withBack }).space()

                centered.shownWhen { countdown() > 0 }.upright.h1 { ::content { countdown().toString() } }

                centered.shownWhen { cameraDenied() }.padded.overlayCard.col {
                    h3("Prescent needs the camera")
                    text("It takes the photos every mode is built from. Nothing leaves your phone.")
                    important.button {
                        text("Allow camera")
                        onClick { cameraPermissionRetries.value += 1 }
                    }
                    button {
                        text("Open app settings")
                        onClick { openAppSettings() }
                    }
                }

                atTopCenter.padded.col {
                    shownWhen { cameraMessage() != null }.warning.card.padded.text { ::content { cameraMessage() ?: "" } }
                    shownWhen { hintShown() }.overlayCard.padded.text { ::content { modeHints[activeMode()] ?: "" } }
                }
            }

            // Claude: one fixed-height slot for the sub-mode chips, so the shutter doesn't move between modes
            sizeConstraints(height = 3.rem).frame {
            centered.shownWhen { captureMode() == "night" }.row {
                listOf("night" to "Handheld", "astro" to "Astro", "startrail" to "Star trails", "composite" to "Light trails").forEach { (kind, label) ->
                    toggleButton { text(label); checked bind nightKind.equalTo(kind) }
                }
            }

            centered.shownWhen { captureMode() == "depth" }.row {
                listOf("focus" to "Focus sweep", "spatial" to "Two lenses").forEach { (kind, label) ->
                    toggleButton { text(label); checked bind depthKind.equalTo(kind) }
                }
            }

            centered.shownWhen { captureMode() == "sphere" }.row {
                listOf("sphere" to "Photo sphere", "sphere3d" to "3D sphere").forEach { (kind, label) ->
                    toggleButton { text(label); checked bind sphereKind.equalTo(kind) }
                }
            }

            centered.shownWhen { captureMode() == "timelapse" }.row {
                listOf("timelapse" to "Timelapse", "hyperlapse" to "Hyperlapse").forEach { (kind, label) ->
                    toggleButton { text(label); checked bind timelapseKind.equalTo(kind) }
                }
            }

            // Claude: Photo has no sub-modes, so its Pro and RAW toggles use this slot instead of crowding the top bar
            centered.shownWhen { captureMode() == "single" }.row {
                upright.toggleButton { text("Pro"); checked bind pro.on }
                upright.toggleButton { text("RAW"); checked bind photoRaw }
            }

            }

            centered.row {
                forEach(lensChoices) { choice ->
                    upright.button {
                        applyDynamicTheme {
                            val selected = cameraLens() == choice.lens && (!photo.active() || photo.zoom() == choice.zoom)
                            if (selected) SelectedSemantic else UnselectedSemantic
                        }
                        text(choice.label)
                        onClick { cameraLens.value = choice.lens; photo.zoom.value = choice.zoom }
                    }
                }
                shownWhen { cameraLabels().any { it.second == "Front" } }.upright.button {
                    icon(flipIcon, "Switch camera")
                    onClick {
                        val labels = cameraLabels.value
                        val front = labels.firstOrNull { it.second == "Front" }?.first
                        cameraLens.value = if (cameraLens.value == front) labels.firstOrNull { it.second == "1×" }?.first ?: 0 else front ?: 0
                        photo.zoom.value = 1f
                    }
                }
            }


// Bookend width is computed reactively per-element (dynamicSizeConstraints) so window resizes
// update the spacers without tearing down this whole tree.

            shownWhen { !captureRequested() }.frame {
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
            }

// 4. The Master State Listener
            reactive {
                val currentLeft = scroll.viewport().left
                val stepPx = itemWidth.px + itemGap.px
                // Claude: the carousel is hidden then and Photo is forced, so its position means nothing
                if (captureRequested()) return@reactive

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

            // ── Launch requests from shortcuts, the Quick Settings tile and other apps ──
            reactive {
                val requested = launchMode() ?: return@reactive
                val (mode, kind) = when (requested) {
                    "astro", "startrail", "composite", "night" -> "night" to requested
                    "focus", "spatial" -> "depth" to requested
                    "sphere", "sphere3d" -> "sphere" to requested
                    "hyperlapse", "timelapse" -> "timelapse" to requested
                    "scan" -> "single" to null
                    else -> requested to null
                }
                when (mode) {
                    "night" -> nightKind.value = kind!!
                    "depth" -> depthKind.value = kind!!
                    "sphere" -> sphereKind.value = kind!!
                    "timelapse" -> timelapseKind.value = kind!!
                }
                launch {
                    // Claude: later than the saved-mode restore in load {}, and after the carousel has laid out
                    delay(400)
                    scrollToMode(mode)
                    launchMode.value = null
                    // Claude: the camera may still be starting after a cold launch
                    if (requested == "scan") { delay(1500); photo.scanTrigger.value += 1 }
                }
            }

            reactive {
                if (!captureRequested()) return@reactive
                captureMode.value = "single"
                launch { delay(400); scrollToMode("single") }
            }

            // ── Bottom controls ────────────────────────────────────────────
            padded.row {
                centered.shownWhen { !captureRequested() }.upright.menuButton {
                    icon(Icon.upload, "Open images")
                    opensMenu {
                        card.col {
                            listOf<Pair<String, (List<String>) -> Page>>(
                                "HDR (bracketed exposures)" to { HdrProcessingPage(it) },
                                "Night (a burst)" to { NightSightPage(it) },
                                "Focus stack (a focus series)" to { FocusStackPage(it) },
                                "Long exposure (a burst)" to { ExtraProcessingPage(ExtraMode.LongExposure, it) },
                            ).forEach { (label, page) ->
                                button {
                                    text(label)
                                    onClick {
                                        val files = context.requestFiles(listOf("image/*"))
                                        val paths = if (files.isEmpty()) emptyList() else copyFileReferencesToPaths(files)
                                        if (paths.isNotEmpty()) GlobalNavigator.main.navigate(page(paths))
                                    }
                                }
                            }
                        }
                    }
                }

                expanding.frame {
                    centered.button {
                        icon(shutterIcon, "Capture")
                        onClick { press() }
                    }
                    centered.shownWhen { captureProgress() != null }.sizeConstraints(width = 5.rem, height = 5.rem)
                        .circularProgress { ::ratio { captureProgress() ?: 0f } }
                }

                // Claude: fills in with the newest saved photo, including ones finished in the background
                centered.shownWhen { !captureRequested() }.sizeConstraints(width = 3.5.rem, height = 3.5.rem).upright.button {
                    image {
                        scaleType = ImageScaleType.Crop
                        ::source { latestSavedMedia()()?.let(::localImage) }
                    }
                    onClick {
                        val latest = latestSavedMedia().value
                        if (latest != null) openInPhotoViewer(latest) else GlobalNavigator.main.navigate(GalleryPage())
                    }
                }
            }

            shownWhen { activeMode() == "sphere" && sphere.frames().size >= 2 }.frame {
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

        }
    }
}

/** Turns this element to stay upright as the phone rotates, while the layout around it stays put. */
private val ElementWriter.CanAddTheme.upright: ElementWriter.CanAddTheme
    get() = dynamicThemed {
        // Claude: 270 becomes -90 so turning back to portrait animates the short way round
        val degrees = deviceRotation()().let { if (it == 270) -90 else it }
        ThemeDerivation {
            it.copy(id = "upright$degrees", cascading = false, transform = Transformation(rotation = degrees.toDouble())).withoutBack
        }
    }

private val modeHints = mapOf(
    "hdr" to "Several exposures merged: bright skies and dark shadows both keep their detail",
    "single" to "An everyday photo, cleaned up from a quick burst. Its options are in Settings",
    "night" to "Handheld: hold still while a series of frames is merged into one bright, clean photo",
    "focus" to "Sweeps the focus to measure depth: refocus, blur the background or get everything sharp afterwards",
    "spatial" to "Two lenses at once measure depth: 3D photos, depth maps and background blur",
    "sphere3d" to "Turn in a full circle for a 3D sphere you can look around in",
    "sphere" to "Point at each dot in turn to cover every direction",
    "startrail" to "On a tripod: stars streak into trails as the night goes on",
    "astro" to "On a tripod: stacks many exposures of the night sky",
    "composite" to "On a tripod: keeps only what gets brighter, like light painting or traffic trails",
    "timelapse" to "On a tripod: a frame every few seconds becomes a sped-up video. Press again to stop",
    "hyperlapse" to "Walk steadily while it takes a frame every half second; the shake is smoothed out afterwards",
) + ExtraMode.entries.associate { it.key to it.hint }

/** A lightning bolt. */
private val flashIcon = Icon(1.5.rem, 1.5.rem, pathDatas = listOf("M7,2v11h3v9l7,-12h-4l4,-8z"))

/** Two arrows chasing each other round, for switching between the front and back cameras. */
private val flipIcon = Icon(
    1.5.rem, 1.5.rem,
    pathDatas = listOf("M12,5V1L7,6l5,5V7c3.31,0 6,2.69 6,6c0,1.01 -0.25,1.97 -0.7,2.8l1.46,1.46C19.54,15.03 20,13.57 20,12c0,-4.42 -3.58,-8 -8,-8zM12,19c-3.31,0 -6,-2.69 -6,-6c0,-1.01 0.25,-1.97 0.7,-2.8L5.24,8.74C4.46,9.97 4,11.43 4,13c0,4.42 3.58,8 8,8v4l5,-5l-5,-5v4z"),
)

/** A "−" button, [label], and a "+" button that calls [change] with `-1` or `1`. */
private fun ElementWriter.CanAddTheme.stepper(label: ReactiveContext.() -> String, change: (Int) -> Unit) {
    row {
        button { text("−"); onClick { change(-1) } }
        centered.expanding.text { ::content { label() } }
        button { text("+"); onClick { change(1) } }
    }
}

/** A camera shutter: a ring around a filled disc. */
private val shutterIcon = Icon(
    4.rem, 4.rem,
    pathDatas = listOf(
        // Claude: the inner circle runs the other way, which cuts it out of the outer one and leaves a ring
        "M12,1a11,11 0 1,1 0,22a11,11 0 1,1 0,-22Z M12,2.5a9.5,9.5 0 1,0 0,19a9.5,9.5 0 1,0 0,-19Z",
        "M12,4a8,8 0 1,1 0,16a8,8 0 1,1 0,-16Z",
    ),
)

private val tourCards = listOf(
    "Pick a mode" to "Swipe the strip above the shutter to change mode. Night, Depth and Sphere have a few kinds each, chosen just above it.",
    "Focus and exposure" to "Tap the preview to focus there and brighten or darken with the slider. Hold to lock focus and exposure. The volume buttons take the photo.",
    "Your photos" to "Processing finishes in the background; the thumbnail by the shutter opens the newest photo, and the Gallery has the rest. Options for every mode are in Settings.",
)

/** Shows the three first-run cards, one at a time, then calls [close]. */
private fun ElementWriter.CanAddTheme.tour(close: () -> Unit) {
    val index = Signal(0)
    card.padded.col {
        h2 { ::content { tourCards[index()].first } }
        text { ::content { tourCards[index()].second } }
        row {
            subtext { ::content { "${index() + 1} of ${tourCards.size}" } }
            expanding.space()
            button {
                text("Skip")
                onClick { close() }
            }
            important.button {
                text { ::content { if (index() == tourCards.lastIndex) "Start" else "Next" } }
                onClick { if (index.value == tourCards.lastIndex) close() else index.value += 1 }
            }
        }
    }
}
