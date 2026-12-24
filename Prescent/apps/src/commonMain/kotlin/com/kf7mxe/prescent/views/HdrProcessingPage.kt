package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.FullscreenPage
import com.kf7mxe.prescent.GlobalNavigator
import com.kf7mxe.prescent.algorithmStore
import com.kf7mxe.prescent.alignmentStore
import com.kf7mxe.prescent.smartFrameSelectionStore
import com.kf7mxe.prescent.hotPixelFixStore
import com.kf7mxe.prescent.shakeFixStore
import com.kf7mxe.prescent.caCorrectionStore
import com.kf7mxe.prescent.lensCorrectionStore
import com.kf7mxe.prescent.smartNRStore
import com.kf7mxe.prescent.contrastSharpeningStore
import com.kf7mxe.prescent.jointDenoiseStore
import com.kf7mxe.prescent.dehazeStore
import com.lightningkite.kiteui.*
import com.lightningkite.kiteui.models.*
import com.lightningkite.kiteui.navigation.Page
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.reactive.context.invoke
import com.lightningkite.reactive.context.reactive
import com.lightningkite.reactive.core.Constant
import com.lightningkite.reactive.core.Reactive
import com.lightningkite.reactive.core.Signal
import com.lightningkite.reactive.extensions.equalTo
import com.kf7mxe.prescent.utils.fmt
import com.kf7mxe.prescent.utils.readTextFile
import com.kf7mxe.prescent.utils.writeTextFile
import com.kf7mxe.prescent.hdrLooksStore
import kotlinx.serialization.json.Json
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/** Each algorithm's technical name and the short name shown on its button; [algorithmStore] keeps the technical name. */
val hdrAlgorithms = listOf(
    "Hybrid" to "Balanced",
    "Contrast Optimizer" to "Punchy",
    "Durand" to "Soft Natural",
    "CLAHE Boost" to "Gritty",
    "Mertens" to "True to Life",
    "Pyramid Fusion" to "Smooth Blend",
    "Guided Fusion" to "Crisp Blend",
    "Retinex" to "Shadow Lift",
    "Saliency Fusion" to "Subject Focus",
    "Reinhard" to "Classic",
    "Drago" to "Bright",
    "Mantiuk" to "Vivid Detail",
    "Fattal" to "Dramatic",
    "iCam06" to "Eye-like",
)

@Routable("/hdr-processing")
class HdrProcessingPage(val images: List<String> = listOf()) : Page, FullscreenPage {
    override val title: Reactive<String> get() = Constant("HDR Processing")

    val alignmentOption = Signal("MTB")
    val tonemapAlgorithm = Signal("Hybrid")
    private val showAdvanced = Signal(false)
    val ghostingStrength = Signal(0.0f)
    val cropAfterAlignment = Signal(false)

    // Mertens parameters
    val contrastWeight = Signal(1.0f)
    val saturationWeight = Signal(1.0f)
    val exposureWeight = Signal(0.0f)

    // Reinhard parameters
    val gamma = Signal(2.2f)
    val intensity = Signal(0.0f)
    val lightAdaptation = Signal(0.0f)
    val colorAdaptation = Signal(0.0f)

    // Drago parameters
    val dragoBias = Signal(0.85f)

    // Mantiuk parameters
    val mantiukScale = Signal(0.75f)

    // Fattal parameters
    val fattalAlpha = Signal(0.1f)
    val fattalBeta = Signal(0.9f)
    val fattalColorSaturation = Signal(0.5f)

    // iCam06 parameters
    val icam06ChromaticAdaptation = Signal(1.0f)
    val icam06LocalAdaptation = Signal(1.0f)

    // Hybrid / Contrast Optimizer shared
    val surrealAmount = Signal(0.5f)

    // Pyramid Fusion params
    val pyramidNoiseStrength = Signal(1.0f)

    // Pre/Post-processing toggles
    val smartFrameSelection = Signal(false)
    val enableHotPixelFix = Signal(false)
    val enableShakeFix = Signal(true)
    val enableCACorrection = Signal(false)
    val enableLensCorrection = Signal(false)
    val enableSmartNR = Signal(false)
    val enableContrastSharpening = Signal(false)

    // Guided Fusion params
    val guidedFusionLevels = Signal(4.0f)
    val guidedFusionSigmaColor = Signal(30.0f)
    val guidedFusionSigmaSpace = Signal(30.0f)

    // Retinex params
    val retinexSigma = Signal(30.0f)
    val retinexCompression = Signal(0.5f)
    val retinexGamma = Signal(0.8f)

    // Saliency Fusion params
    val saliencyWeight = Signal(0.4f)

    // Pre/post toggles
    val enableJointDenoise = Signal(false)
    val enableDehaze = Signal(false)
    val dehazePatchSize = Signal(15.0f)
    val dehazeOmega = Signal(0.95f)
    val superResolutionScale = Signal(0.0f)
    val artisticEffect = Signal("None")
    val artisticOrtonBlurRadius = Signal(15.0f)
    val artisticOrtonOpacity = Signal(0.4f)
    val artisticMiniatureFocusY = Signal(0.5f)
    val artisticMiniatureBlurHeight = Signal(0.3f)
    val artisticBokehRadius = Signal(25.0f)

    val processing = Signal(false)
    val previewProcessing = Signal(false)
    val resultImagePath = Signal<String?>(null)
    val previewImagePath = Signal<String?>(null)
    val saveSuccess = Signal(false)
    val error = Signal<String?>(null)

    private var previewJob: Job? = null
    private val mountTrigger = Signal(0)
    private var previewGuard = false


    /** Path of each algorithm's thumbnail, filled in as they finish. */
    private val thumbnails = Signal(mapOf<String, String>())
    private var thumbnailJob: Job? = null

    override fun ElementWriter.CanAddTheme.render() {
        col {
            if (images.isEmpty()) {
                padded.button {
                    icon(Icon.arrowBack, "Back")
                    onClick { GlobalNavigator.main.goBack() }
                }
                centered.expanding.text("No images selected. Go back and choose images.")
                return@col
            }

            load {
                algorithmStore().takeIf { it.isNotBlank() }?.let { tonemapAlgorithm.value = it }
                alignmentStore().takeIf { it.isNotBlank() }?.let { alignmentOption.value = it }
                smartFrameSelection.value = smartFrameSelectionStore().toBoolean()
                enableHotPixelFix.value = hotPixelFixStore().toBoolean()
                enableShakeFix.value = shakeFixStore().toBoolean()
                enableCACorrection.value = caCorrectionStore().toBoolean()
                enableLensCorrection.value = lensCorrectionStore().toBoolean()
                enableSmartNR.value = smartNRStore().toBoolean()
                enableContrastSharpening.value = contrastSharpeningStore().toBoolean()
                enableJointDenoise.value = jointDenoiseStore().toBoolean()
                enableDehaze.value = dehazeStore().toBoolean()
                // Claude: a set saved before reopens with the settings it was saved with
                readTextFile(sidecarPath)?.let { json ->
                    try { applySettings(Json.decodeFromString(HdrSettings.serializer(), json)) } catch (e: Exception) { }
                }
                // Signals the persistence reactive below that restoring is done; it must not
                // write to the stores before this point or it would clobber saved settings.
                mountTrigger.value = 1
            }

            processingFrame(
                title = "HDR Processing",
                saving = processing,
                canSave = { true },
                onSave = { processHdrInternal(fullSize = true) },
                success = { if (saveSuccess()) "✓ Saved to gallery!" else null },
                error = error,
                original = { images[images.size / 2] },
                inputs = images,
                edited = { resultImagePath() ?: previewImagePath() },
                snapshot = ::currentSettings,
                restore = { applySettings(it as HdrSettings) },
                preview = {
                    image {
                        reactive {
                            val full = resultImagePath()
                            val prev = previewImagePath()
                            when {
                                full != null -> {
                                    source = localImage(full)
                                    visible = true
                                    opacity = 1.0
                                }
                                prev != null -> {
                                    source = localImage(prev)
                                    visible = true
                                    opacity = 0.7
                                }
                                else -> visible = false
                            }
                        }
                    }

                    shownWhen { processing() || (previewProcessing() && previewImagePath() == null) }.frame {
                        atBottomCenter.activityIndicator()
                    }

                    shownWhen {
                        !processing() && !previewProcessing()
                            && previewImagePath() == null && resultImagePath() == null
                    }.frame {
                        centered.text("Adjust settings to preview")
                    }

                    // Processing/preview label overlay
                    shownWhen { previewProcessing() && previewImagePath() != null }.frame {
                        atCenterEnd.padded.text("Updating preview…")
                    }
                },
                settings = {
                    row {
                        expanding.toggleButton { text("Basic"); checked bind showAdvanced.equalTo(false) }
                        expanding.toggleButton { text("Advanced"); checked bind showAdvanced.equalTo(true) }
                    }
                    looksRow(hdrLooksStore, HdrSettings.serializer(), ::currentSettings, ::applySettings)
                    scrollingHorizontally.row {
                        hdrAlgorithms.forEach { (alg, name) ->
                            toggleButton {
                                col {
                                    // Claude: on Android the image swallows taps meant for the toggle, so it's its own button
                                    centered.sizedBox(SizeConstraints(width = 5.rem, height = 5.rem)).unpadded.button {
                                        onClick { tonemapAlgorithm.value = alg }
                                        image {
                                            scaleType = ImageScaleType.Crop
                                            reactive {
                                                val path = thumbnails()[alg]
                                                visible = path != null
                                                if (path != null) source = localImage(path)
                                            }
                                        }
                                        centered.shownWhen { thumbnails()[alg] == null }.activityIndicator()
                                    }
                                    centered.text(name)
                                    centered.subtext(alg)
                                }
                                checked bind tonemapAlgorithm.equalTo(alg)
                            }
                        }
                    }
                    expanding.scrolling.col {
                        shownWhen { !showAdvanced() }.col {
                            shownWhen {
                                tonemapAlgorithm() == "Hybrid" ||
                                tonemapAlgorithm() == "Contrast Optimizer" ||
                                tonemapAlgorithm() == "Durand" ||
                                tonemapAlgorithm() == "CLAHE Boost"
                            }.card.padded.col {
                                h2 { content = "Lighting Adjustments" }
                                col {
                                    text { ::content {
                                        val s = surrealAmount()
                                        when {
                                            s < 0.25 -> "Natural"
                                            s < 0.45 -> "Balanced → Natural"
                                            s < 0.55 -> "Balanced"
                                            s < 0.75 -> "Surreal → Balanced"
                                            else -> "Surreal"
                                        }
                                    } }
                                    slider { range(0.0f, 1.0f, 0.05f); value.bind(surrealAmount) }; tickEvery(surrealAmount, 0.25f)
                                }
                            }
                            card.padded.col {
                                row {
                                    toggleButton {
                                        text("Fix Shake Blur"); checked bind enableShakeFix
                                    }
                                }
                                subtext("Undo each frame's shake as the gyroscope recorded it (photos taken in this app)")
                            }
                            // ── Randomize Button ─────────────────────────────────────────
                            padded.important.button {
                                text("Surprise Me!")
                                onClick { randomizeSettings() }
                            }
                        }

                        shownWhen { showAdvanced() }.col {
                            card.padded.col {
                                // ── Per-algorithm settings ────────────────────────────

                                // Hybrid (Reinhard + unsharp mask on luminance)
                                shownWhen { tonemapAlgorithm() == "Hybrid" }.col {
                                    h2 { content = "Hybrid: Base + Detail" }
                                    subtext("Reinhard tone mapping with unsharp mask detail enhancement on luminance")
                                    col {
                                        text { ::content { "Gamma: ${gamma().fmt()}" } }
                                        slider { range(0.1f, 5.0f, 0.1f); value.bind(gamma) }; tickEvery(gamma, 1f)
                                    }
                                    col {
                                        text { ::content { "Intensity: ${intensity().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(intensity) }; tickEvery(intensity, 1f)
                                    }
                                    col {
                                        text { ::content { "Detail Radius: ${fattalAlpha().fmt()}" } }
                                        slider { range(0.01f, 0.5f, 0.01f); value.bind(fattalAlpha) }
                                    }
                                    col {
                                        text { ::content { "Detail Strength: ${fattalBeta().fmt()}" } }
                                        slider { range(0.1f, 1.0f, 0.05f); value.bind(fattalBeta) }
                                    }
                                    col {
                                        text { ::content { "Color Saturation: ${fattalColorSaturation().fmt()}" } }
                                        slider { range(0.0f, 1.0f, 0.05f); value.bind(fattalColorSaturation) }; tickEvery(fattalColorSaturation, 0.25f)
                                    }
                                }

                                // Contrast Optimizer (Mertens + unsharp mask on luminance)
                                shownWhen { tonemapAlgorithm() == "Contrast Optimizer" }.col {
                                    h2 { content = "Contrast Optimizer" }
                                    subtext("Clean Mertens fusion + unsharp mask detail on luminance only")
                                    col {
                                        text { ::content { "Contrast: ${contrastWeight().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(contrastWeight) }; tickEvery(contrastWeight, 1f)
                                    }
                                    col {
                                        text { ::content { "Saturation: ${saturationWeight().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(saturationWeight) }; tickEvery(saturationWeight, 1f)
                                    }
                                    col {
                                        text { ::content { "Detail Radius: ${fattalAlpha().fmt()}" } }
                                        slider { range(0.01f, 0.5f, 0.01f); value.bind(fattalAlpha) }
                                    }
                                    col {
                                        text { ::content { "Detail Strength: ${fattalBeta().fmt()}" } }
                                        slider { range(0.1f, 1.0f, 0.05f); value.bind(fattalBeta) }
                                    }
                                }

                                // Durand (Bilateral Filter)
                                shownWhen { tonemapAlgorithm() == "Durand" }.col {
                                    h2 { content = "Durand Bilateral Filter" }
                                    subtext("Edge-preserving base/detail in log-luminance. Compresses large contrast while retaining fine detail.")
                                    col {
                                        text { ::content { "Gamma: ${gamma().fmt()}" } }
                                        slider { range(0.1f, 5.0f, 0.1f); value.bind(gamma) }; tickEvery(gamma, 1f)
                                    }
                                    col {
                                        text { ::content { "Radius: ${fattalAlpha().fmt()}" } }
                                        slider { range(0.01f, 0.5f, 0.01f); value.bind(fattalAlpha) }
                                    }
                                    col {
                                        text { ::content { "Saturation: ${saturationWeight().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(saturationWeight) }; tickEvery(saturationWeight, 1f)
                                    }
                                }

                                // CLAHE Boost
                                shownWhen { tonemapAlgorithm() == "CLAHE Boost" }.col {
                                    h2 { content = "CLAHE Boost" }
                                    subtext("Mertens fusion + CLAHE on luminance for natural local contrast")
                                    col {
                                        text { ::content { "Contrast: ${contrastWeight().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(contrastWeight) }; tickEvery(contrastWeight, 1f)
                                    }
                                    col {
                                        text { ::content { "Saturation: ${saturationWeight().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(saturationWeight) }; tickEvery(saturationWeight, 1f)
                                    }
                                }
                                // Pyramid Fusion (Laplacian multi-scale)
                                shownWhen { tonemapAlgorithm() == "Pyramid Fusion" }.col {
                                    h2 { content = "Pyramid Fusion" }
                                    subtext("Multi-scale Laplacian pyramid merging with noise-aware weights. PhotonCamera-inspired.")
                                    col {
                                        text { ::content { "Noise Strength: ${pyramidNoiseStrength().fmt()}" } }
                                        slider { range(0.0f, 3.0f, 0.1f); value.bind(pyramidNoiseStrength) }; tickEvery(pyramidNoiseStrength, 1f)
                                    }
                                }
                                // Guided Fusion (edge-aware multi-scale)
                                shownWhen { tonemapAlgorithm() == "Guided Fusion" }.col {
                                    h2 { content = "Guided Fusion" }
                                    subtext("Edge-aware multi-scale blending via bilateral filter. No halos on high-contrast edges.")
                                    col {
                                        text { ::content { "Levels: ${guidedFusionLevels().fmt()}" } }
                                        slider { max = 6.0f; min = 2.0f; step = 1.0f; value.bind(guidedFusionLevels) }
                                    }
                                    col {
                                        text { ::content { "Sigma Color: ${guidedFusionSigmaColor().fmt()}" } }
                                        slider { max = 80.0f; min = 5.0f; step = 5.0f; value.bind(guidedFusionSigmaColor) }
                                    }
                                    col {
                                        text { ::content { "Sigma Space: ${guidedFusionSigmaSpace().fmt()}" } }
                                        slider { max = 80.0f; min = 5.0f; step = 5.0f; value.bind(guidedFusionSigmaSpace) }
                                    }
                                }
                                // Retinex Tone Mapping
                                shownWhen { tonemapAlgorithm() == "Retinex" }.col {
                                    h2 { content = "Retinex Tone Mapping" }
                                    subtext("Decomposes into illumination × reflectance. Compresses lighting, preserves detail — very natural results.")
                                    col {
                                        text { ::content { "Sigma: ${retinexSigma().fmt()}" } }
                                        slider { max = 80.0f; min = 5.0f; step = 1.0f; value.bind(retinexSigma) }
                                    }
                                    col {
                                        text { ::content { "Compression: ${retinexCompression().fmt()}" } }
                                        slider { range(0.1f, 1.0f, 0.05f); value.bind(retinexCompression) }
                                    }
                                    col {
                                        text { ::content { "Gamma: ${retinexGamma().fmt()}" } }
                                        slider { range(0.3f, 1.5f, 0.05f); value.bind(retinexGamma) }
                                    }
                                }
                                // Saliency-Weighted Fusion
                                shownWhen { tonemapAlgorithm() == "Saliency Fusion" }.col {
                                    h2 { content = "Saliency Fusion" }
                                    subtext("Weights each pixel by visual saliency. Keeps sky well-exposed while preserving attention-grabbing foreground detail.")
                                    col {
                                        text { ::content { "Saliency Weight: ${saliencyWeight().fmt()}" } }
                                        slider { range(0.0f, 1.0f, 0.05f); value.bind(saliencyWeight) }; tickEvery(saliencyWeight, 0.25f)
                                    }
                                }
                                // Mertens (Exposure Fusion)
                                shownWhen { tonemapAlgorithm() == "Mertens" }.col {
                                    h2 { content = "Exposure Fusion Settings" }
                                    col {
                                        text { ::content { "Contrast: ${contrastWeight().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(contrastWeight) }; tickEvery(contrastWeight, 1f)
                                    }
                                    col {
                                        text { ::content { "Saturation: ${saturationWeight().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(saturationWeight) }; tickEvery(saturationWeight, 1f)
                                    }
                                    col {
                                        text { ::content { "Exposure: ${exposureWeight().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(exposureWeight) }; tickEvery(exposureWeight, 1f)
                                    }
                                }

                                // Reinhard
                                shownWhen { tonemapAlgorithm() == "Reinhard" }.col {
                                    h2 { content = "Reinhard Tone Mapping" }
                                    col {
                                        text { ::content { "Gamma: ${gamma().fmt()}" } }
                                        slider { range(0.1f, 5.0f, 0.1f); value.bind(gamma) }; tickEvery(gamma, 1f)
                                    }
                                    col {
                                        text { ::content { "Intensity: ${intensity().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(intensity) }; tickEvery(intensity, 1f)
                                    }
                                    col {
                                        text { ::content { "Light Adaptation: ${lightAdaptation().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(lightAdaptation) }; tickEvery(lightAdaptation, 1f)
                                    }
                                    col {
                                        text { ::content { "Color Adaptation: ${colorAdaptation().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(colorAdaptation) }; tickEvery(colorAdaptation, 1f)
                                    }
                                }

                                // Drago
                                shownWhen { tonemapAlgorithm() == "Drago" }.col {
                                    h2 { content = "Drago Tone Mapping" }
                                    col {
                                        text { ::content { "Gamma: ${gamma().fmt()}" } }
                                        slider { range(0.1f, 5.0f, 0.1f); value.bind(gamma) }; tickEvery(gamma, 1f)
                                    }
                                    col {
                                        text { ::content { "Saturation: ${saturationWeight().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(saturationWeight) }; tickEvery(saturationWeight, 1f)
                                    }
                                    col {
                                        text { ::content { "Bias: ${dragoBias().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(dragoBias) }; tickEvery(dragoBias, 1f)
                                    }
                                }

                                // Mantiuk
                                shownWhen { tonemapAlgorithm() == "Mantiuk" }.col {
                                    h2 { content = "Mantiuk Tone Mapping" }
                                    col {
                                        text { ::content { "Gamma: ${gamma().fmt()}" } }
                                        slider { range(0.1f, 5.0f, 0.1f); value.bind(gamma) }; tickEvery(gamma, 1f)
                                    }
                                    col {
                                        text { ::content { "Saturation: ${saturationWeight().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(saturationWeight) }; tickEvery(saturationWeight, 1f)
                                    }
                                    col {
                                        text { ::content { "Scale: ${mantiukScale().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(mantiukScale) }; tickEvery(mantiukScale, 1f)
                                    }
                                }

                                // Fattal Gradient Domain
                                shownWhen { tonemapAlgorithm() == "Fattal" }.col {
                                    h2 { content = "Fattal Gradient Domain" }
                                    col {
                                        text { ::content { "Alpha (threshold): ${fattalAlpha().fmt()}" } }
                                        slider { range(0.01f, 0.5f, 0.01f); value.bind(fattalAlpha) }
                                    }
                                    col {
                                        text { ::content { "Beta (attenuation): ${fattalBeta().fmt()}" } }
                                        slider { range(0.1f, 1.0f, 0.05f); value.bind(fattalBeta) }
                                    }
                                    col {
                                        text { ::content { "Color Saturation: ${fattalColorSaturation().fmt()}" } }
                                        slider { range(0.0f, 1.0f, 0.05f); value.bind(fattalColorSaturation) }; tickEvery(fattalColorSaturation, 0.25f)
                                    }
                                }

                                // iCam06 Perceptual
                                shownWhen { tonemapAlgorithm() == "iCam06" }.col {
                                    h2 { content = "iCam06 Perceptual Model" }
                                    col {
                                        text { ::content { "Chromatic Adaptation: ${icam06ChromaticAdaptation().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(icam06ChromaticAdaptation) }; tickEvery(icam06ChromaticAdaptation, 1f)
                                    }
                                    col {
                                        text { ::content { "Local Adaptation: ${icam06LocalAdaptation().fmt()}" } }
                                        slider { range(0.1f, 5.0f, 0.1f); value.bind(icam06LocalAdaptation) }; tickEvery(icam06LocalAdaptation, 1f)
                                    }
                                    col {
                                        text { ::content { "Color Sat: ${saturationWeight().fmt()}" } }
                                        slider { range(0.0f, 2.0f, 0.1f); value.bind(saturationWeight) }; tickEvery(saturationWeight, 1f)
                                    }
                                }
                            }

                            // ── Enhancements (pre/post processing) ──────────────────────
                            card.padded.col {
                                h2 { content = "Enhancements" }
                                subtext("Pre-process each frame before alignment and post-process the final result")
                                col {
                                    row {
                                        toggleButton {
                                            text("Smart Frame Selection"); checked bind smartFrameSelection
                                        }
                                    }
                                    subtext("Drop blurry frames before processing")
                                }
                                col {
                                    row {
                                        toggleButton {
                                            text("Hot Pixel Fix"); checked bind enableHotPixelFix
                                        }
                                        toggleButton {
                                            text("CA Correction"); checked bind enableCACorrection
                                        }
                                    }
                                    row {
                                        toggleButton {
                                            text("Lens Correction"); checked bind enableLensCorrection
                                        }
                                        toggleButton {
                                            text("Smart NR"); checked bind enableSmartNR
                                        }
                                    }
                                    row {
                                        toggleButton {
                                            text("Contrast Sharpening"); checked bind enableContrastSharpening
                                        }
                                    }
                                }
                            }

                            // ── Effects (dehaze, super-res, artistic) ────────────────────
                            card.padded.col {
                                h2 { content = "Effects" }
                                subtext("Post-processing filters applied to the final result")
                                col {
                                    row { toggleButton { text("Dehaze"); checked bind enableDehaze } }
                                    shownWhen { enableDehaze() }.col {
                                        subtext("Dark channel prior — removes haze from landscapes")
                                        col {
                                            text { ::content { "Patch Size: ${dehazePatchSize().toInt()}" } }
                                            slider { max = 31.0f; min = 7.0f; step = 2.0f; value.bind(dehazePatchSize) }
                                        }
                                        col {
                                            text { ::content { "Strength: ${dehazeOmega().fmt()}" } }
                                            slider { range(0.5f, 1.0f, 0.05f); value.bind(dehazeOmega) }
                                        }
                                    }
                                }
                                col {
                                    text { ::content { "Upscale: ${if (superResolutionScale() < 1.5f) "Off" else "${superResolutionScale().toInt()}x"}" } }
                                    slider { range(0.0f, 4.0f, 1.0f); value.bind(superResolutionScale) }
                                    subtext("0 = off, 2-4 = upscale factor. 2x recommended for best quality.")
                                }
                                col {
                                    row { toggleButton { text("Joint Denoise"); checked bind enableJointDenoise } }
                                    shownWhen { enableJointDenoise() }.col {
                                        subtext("Uses well-exposed frame as guide to denoise dark brackets")
                                    }
                                }
                                col {
                                    h3 { content = "Artistic Effect" }
                                    row {
                                        listOf("None", "Orton", "Miniature", "Bokeh").forEach { opt ->
                                            expanding.toggleButton {
                                                text(opt); checked bind artisticEffect.equalTo(opt)
                                            }
                                        }
                                    }
                                    shownWhen { artisticEffect() == "Orton" }.col {
                                        col {
                                            text { ::content { "Blur Radius: ${artisticOrtonBlurRadius().toInt()}" } }
                                            slider { max = 41.0f; min = 3.0f; step = 2.0f; value.bind(artisticOrtonBlurRadius) }
                                        }
                                        col {
                                            text { ::content { "Opacity: ${artisticOrtonOpacity().fmt()}" } }
                                            slider { range(0.1f, 1.0f, 0.05f); value.bind(artisticOrtonOpacity) }
                                        }
                                    }
                                    shownWhen { artisticEffect() == "Miniature" }.col {
                                        col {
                                            text { ::content { "Focus Y: ${artisticMiniatureFocusY().fmt()}" } }
                                            slider { range(0.0f, 1.0f, 0.05f); value.bind(artisticMiniatureFocusY) }; tickEvery(artisticMiniatureFocusY, 0.25f)
                                        }
                                        col {
                                            text { ::content { "Blur Height: ${artisticMiniatureBlurHeight().fmt()}" } }
                                            slider { range(0.1f, 0.8f, 0.05f); value.bind(artisticMiniatureBlurHeight) }
                                        }
                                    }
                                    shownWhen { artisticEffect() == "Bokeh" }.col {
                                        col {
                                            text { ::content { "Blur Radius: ${artisticBokehRadius().toInt()}" } }
                                            slider { max = 71.0f; min = 3.0f; step = 2.0f; value.bind(artisticBokehRadius) }
                                        }
                                    }
                                }
                            }

                            // ── Alignment Settings ────────────────────────────────────
                            card.padded.col {
                                h2 { content = "Alignment" }
                                row {
                                    listOf("MTB", "ECC", "Feature", "Skip").forEach { opt ->
                                        expanding.toggleButton {
                                            text(opt)
                                            checked bind alignmentOption.equalTo(opt)
                                        }
                                    }
                                }
                                col {
                                    text { ::content { "Ghosting Removal: ${ghostingStrength().fmt()}" } }
                                    slider { range(0.0f, 1.0f, 0.05f); value.bind(ghostingStrength) }; tickEvery(ghostingStrength, 0.25f)
                                }
                                row {
                                    text("Crop After Alignment")
                                    switch { checked bind cropAfterAlignment }
                                }
                            }

                            // ── Input image strip ─────────────────────────────────────
                            padded.row {
                                images.forEach { path ->
                                    // Use the raw path as-is; content:// URIs are fine here
                                    sizedBox(SizeConstraints(width = 5.rem, height = 5.rem)).image {
                                        source = localImage(path)
                                    }
                                }
                            }
                        }
                    }
                },
            )

            listOf(
                smartFrameSelection to smartFrameSelectionStore,
                enableHotPixelFix to hotPixelFixStore,
                enableShakeFix to shakeFixStore,
                enableCACorrection to caCorrectionStore,
                enableLensCorrection to lensCorrectionStore,
                enableSmartNR to smartNRStore,
                enableContrastSharpening to contrastSharpeningStore,
                enableJointDenoise to jointDenoiseStore,
                enableDehaze to dehazeStore,
            ).forEach { (toggle, store) ->
                var restored = true
                reactive {
                    if (mountTrigger() == 0) return@reactive
                    val value = toggle()
                    // Claude: the first value after load{} is the restored one, possibly from this set's sidecar;
                    // only later changes are the user's and become their defaults
                    if (restored) { restored = false; return@reactive }
                    store.value = value.toString()
                }
            }

            reactive {
                if (mountTrigger() == 0) return@reactive
                // Claude: only the steps every algorithm shares; each thumbnail shows its algorithm's own defaults
                val settings = HdrSettings(
                    algorithm = "",
                    alignment = alignmentOption(),
                    ghostingStrength = ghostingStrength(),
                    cropAfterAlignment = cropAfterAlignment(),
                    smartFrameSelection = smartFrameSelection(),
                    enableHotPixelFix = enableHotPixelFix(),
                    enableShakeFix = enableShakeFix(),
                    enableCACorrection = enableCACorrection(),
                    enableLensCorrection = enableLensCorrection(),
                    enableJointDenoise = enableJointDenoise(),
                    enableSmartNR = enableSmartNR(),
                    enableContrastSharpening = enableContrastSharpening(),
                    enableDehaze = enableDehaze(),
                    dehazePatchSize = dehazePatchSize().toInt(),
                    dehazeOmega = dehazeOmega(),
                    artisticEffect = artisticEffect(),
                    artisticOrtonBlurRadius = artisticOrtonBlurRadius().toInt(),
                    artisticOrtonOpacity = artisticOrtonOpacity(),
                    artisticMiniatureFocusY = artisticMiniatureFocusY(),
                    artisticMiniatureBlurHeight = artisticMiniatureBlurHeight(),
                    artisticBokehRadius = artisticBokehRadius().toInt(),
                )
                thumbnailJob?.cancel()
                thumbnailJob = launch {
                    delay(PREVIEW_DEBOUNCE_MS)
                    // Claude: let the main preview go first; it's what the user is waiting on
                    previewJob?.join()
                    previewHdrAlgorithms(images, settings, maxSize = 256, hdrAlgorithms.map { it.first }) { alg, path ->
                        if (path != null) thumbnails.value += alg to path
                    }
                }
            }

            reactive {
                tonemapAlgorithm()
                alignmentOption()
                contrastWeight()
                saturationWeight()
                exposureWeight()
                gamma()
                intensity()
                lightAdaptation()
                colorAdaptation()
                dragoBias()
                mantiukScale()
                ghostingStrength()
                cropAfterAlignment()
                fattalAlpha()
                fattalBeta()
                fattalColorSaturation()
                icam06ChromaticAdaptation()
                icam06LocalAdaptation()
                surrealAmount()
                pyramidNoiseStrength()
                smartFrameSelection()
                enableHotPixelFix()
                enableShakeFix()
                enableCACorrection()
                enableLensCorrection()
                enableSmartNR()
                enableContrastSharpening()
                guidedFusionLevels()
                guidedFusionSigmaColor()
                guidedFusionSigmaSpace()
                retinexSigma()
                retinexCompression()
                retinexGamma()
                saliencyWeight()
                enableJointDenoise()
                enableDehaze()
                dehazePatchSize()
                dehazeOmega()
                superResolutionScale()
                artisticEffect()
                artisticOrtonBlurRadius()
                artisticOrtonOpacity()
                artisticMiniatureFocusY()
                artisticMiniatureBlurHeight()
                artisticBokehRadius()
                mountTrigger()

                // A settings change invalidates the saved full-size result shown above.
                resultImagePath.value = null
                // Claude: the new preview waits for the old one to actually stop, so renders never overlap
                val previous = previewJob
                previous?.cancel()
                previewJob = launch {
                    previous?.join()
                    delay(PREVIEW_DEBOUNCE_MS)
                    processHdrInternal(fullSize = false)
                }
            }
        }
    }

    /** Returns the settings as they stand in the controls. */
    private fun currentSettings() = HdrSettings(
        algorithm = tonemapAlgorithm.value,
        alignment = alignmentOption.value,
        contrastWeight = contrastWeight.value,
        saturationWeight = saturationWeight.value,
        exposureWeight = exposureWeight.value,
        gamma = gamma.value,
        intensity = intensity.value,
        lightAdaptation = lightAdaptation.value,
        colorAdaptation = colorAdaptation.value,
        dragoBias = dragoBias.value,
        mantiukScale = mantiukScale.value,
        ghostingStrength = ghostingStrength.value,
        cropAfterAlignment = cropAfterAlignment.value,
        fattalAlpha = fattalAlpha.value,
        fattalBeta = fattalBeta.value,
        fattalColorSaturation = fattalColorSaturation.value,
        icam06ChromaticAdaptation = icam06ChromaticAdaptation.value,
        icam06LocalAdaptation = icam06LocalAdaptation.value,
        surrealAmount = surrealAmount.value,
        pyramidNoiseStrength = pyramidNoiseStrength.value,
        enableHotPixelFix = enableHotPixelFix.value,
        enableShakeFix = enableShakeFix.value,
        enableCACorrection = enableCACorrection.value,
        enableLensCorrection = enableLensCorrection.value,
        enableSmartNR = enableSmartNR.value,
        enableContrastSharpening = enableContrastSharpening.value,
        smartFrameSelection = smartFrameSelection.value,
        guidedFusionLevels = guidedFusionLevels.value.toInt(),
        guidedFusionSigmaColor = guidedFusionSigmaColor.value,
        guidedFusionSigmaSpace = guidedFusionSigmaSpace.value,
        retinexSigma = retinexSigma.value,
        retinexCompression = retinexCompression.value,
        retinexGamma = retinexGamma.value,
        saliencyWeight = saliencyWeight.value,
        enableJointDenoise = enableJointDenoise.value,
        enableDehaze = enableDehaze.value,
        dehazePatchSize = dehazePatchSize.value.toInt(),
        dehazeOmega = dehazeOmega.value,
        superResolutionScale = superResolutionScale.value.toInt(),
        artisticEffect = artisticEffect.value,
        artisticOrtonBlurRadius = artisticOrtonBlurRadius.value.toInt(),
        artisticOrtonOpacity = artisticOrtonOpacity.value,
        artisticMiniatureFocusY = artisticMiniatureFocusY.value,
        artisticMiniatureBlurHeight = artisticMiniatureBlurHeight.value,
        artisticBokehRadius = artisticBokehRadius.value.toInt()
    )

    /** Sets every control to [s], as when a saved look or a saved set's settings are loaded. */
    private fun applySettings(s: HdrSettings) {
        tonemapAlgorithm.value = s.algorithm
        alignmentOption.value = s.alignment
        contrastWeight.value = s.contrastWeight
        saturationWeight.value = s.saturationWeight
        exposureWeight.value = s.exposureWeight
        gamma.value = s.gamma
        intensity.value = s.intensity
        lightAdaptation.value = s.lightAdaptation
        colorAdaptation.value = s.colorAdaptation
        dragoBias.value = s.dragoBias
        mantiukScale.value = s.mantiukScale
        ghostingStrength.value = s.ghostingStrength
        cropAfterAlignment.value = s.cropAfterAlignment
        fattalAlpha.value = s.fattalAlpha
        fattalBeta.value = s.fattalBeta
        fattalColorSaturation.value = s.fattalColorSaturation
        icam06ChromaticAdaptation.value = s.icam06ChromaticAdaptation
        icam06LocalAdaptation.value = s.icam06LocalAdaptation
        surrealAmount.value = s.surrealAmount
        pyramidNoiseStrength.value = s.pyramidNoiseStrength
        enableHotPixelFix.value = s.enableHotPixelFix
        enableShakeFix.value = s.enableShakeFix
        enableCACorrection.value = s.enableCACorrection
        enableLensCorrection.value = s.enableLensCorrection
        enableSmartNR.value = s.enableSmartNR
        enableContrastSharpening.value = s.enableContrastSharpening
        smartFrameSelection.value = s.smartFrameSelection
        guidedFusionLevels.value = s.guidedFusionLevels.toFloat()
        guidedFusionSigmaColor.value = s.guidedFusionSigmaColor
        guidedFusionSigmaSpace.value = s.guidedFusionSigmaSpace
        retinexSigma.value = s.retinexSigma
        retinexCompression.value = s.retinexCompression
        retinexGamma.value = s.retinexGamma
        saliencyWeight.value = s.saliencyWeight
        enableJointDenoise.value = s.enableJointDenoise
        enableDehaze.value = s.enableDehaze
        dehazePatchSize.value = s.dehazePatchSize.toFloat()
        dehazeOmega.value = s.dehazeOmega
        superResolutionScale.value = s.superResolutionScale.toFloat()
        artisticEffect.value = s.artisticEffect
        artisticOrtonBlurRadius.value = s.artisticOrtonBlurRadius.toFloat()
        artisticOrtonOpacity.value = s.artisticOrtonOpacity
        artisticMiniatureFocusY.value = s.artisticMiniatureFocusY
        artisticMiniatureBlurHeight.value = s.artisticMiniatureBlurHeight
        artisticBokehRadius.value = s.artisticBokehRadius.toFloat()
    }

    /** Where this set's settings are saved, beside its frames, so reopening it picks up where Save left off. */
    private val sidecarPath get() = images[0].substringBeforeLast('/') + "/prescent-hdr.json"

    private suspend fun processHdrInternal(fullSize: Boolean) {
        if (fullSize) {
            if (processing.value) return
            processing.value = true
            saveSuccess.value = false
        } else {
            if (previewGuard) return
            previewGuard = true
            previewProcessing.value = true
        }
        error.value = null

        try {
            val hdrSettings = currentSettings()
            val result = processHdr(
                images,
                hdrSettings,
                maxSize = if (fullSize) 0 else 1024,
            )
            if (fullSize) {
                resultImagePath.value = result
                if (result != null) {
                    saveSuccess.value = true
                    writeTextFile(sidecarPath, Json.encodeToString(HdrSettings.serializer(), hdrSettings))
                }
                else error.value = "Processing failed — no result produced"
            } else {
                previewImagePath.value = result
            }
        } catch (e: kotlinx.coroutines.CancellationException) {
            throw e
        } catch (e: Exception) {
            e.printStackTrace()
            error.value = e.message ?: "Processing failed"
        } finally {
            if (fullSize) processing.value = false
            else { previewProcessing.value = false; previewGuard = false }
        }
    }

    private fun randomizeSettings() {
        val rng = kotlin.random.Random
        val hybridAlgorithms = listOf("Hybrid", "Contrast Optimizer", "Durand", "CLAHE Boost", "Pyramid Fusion", "Guided Fusion", "Retinex", "Saliency Fusion")
        val singleAlgorithms = listOf("Mertens", "Reinhard", "Drago", "Mantiuk", "Fattal", "iCam06")

        tonemapAlgorithm.value = if (rng.nextFloat() < 0.5f) {
            hybridAlgorithms[rng.nextInt(hybridAlgorithms.size)]
        } else {
            singleAlgorithms[rng.nextInt(singleAlgorithms.size)]
        }

        alignmentOption.value = listOf("MTB", "ECC", "Feature", "Skip")[rng.nextInt(4)]
        ghostingStrength.value = rng.nextFloat() * 0.8f
        cropAfterAlignment.value = rng.nextBoolean()

        contrastWeight.value = 0.5f + rng.nextFloat() * 1.5f
        saturationWeight.value = 0.5f + rng.nextFloat() * 1.5f
        exposureWeight.value = rng.nextFloat() * 1.5f
        gamma.value = 0.5f + rng.nextFloat() * 3.0f
        intensity.value = rng.nextFloat() * 1.5f
        lightAdaptation.value = rng.nextFloat() * 1.5f
        colorAdaptation.value = rng.nextFloat() * 1.5f
        dragoBias.value = 0.3f + rng.nextFloat() * 1.2f
        mantiukScale.value = 0.2f + rng.nextFloat() * 1.5f
        fattalAlpha.value = 0.02f + rng.nextFloat() * 0.4f
        fattalBeta.value = 0.2f + rng.nextFloat() * 0.7f
        fattalColorSaturation.value = rng.nextFloat() * 0.8f
        icam06ChromaticAdaptation.value = 0.5f + rng.nextFloat() * 1.5f
        icam06LocalAdaptation.value = 0.5f + rng.nextFloat() * 4.0f
        surrealAmount.value = rng.nextFloat()
        pyramidNoiseStrength.value = 0.5f + rng.nextFloat() * 2.5f
        smartFrameSelection.value = rng.nextBoolean()
        enableHotPixelFix.value = rng.nextBoolean()
        enableCACorrection.value = rng.nextBoolean()
        enableLensCorrection.value = rng.nextBoolean()
        enableSmartNR.value = rng.nextBoolean()
        enableContrastSharpening.value = rng.nextBoolean()
        guidedFusionLevels.value = (2 + rng.nextInt(4)).toFloat()
        guidedFusionSigmaColor.value = 10f + rng.nextFloat() * 50f
        guidedFusionSigmaSpace.value = 10f + rng.nextFloat() * 50f
        retinexSigma.value = 5f + rng.nextFloat() * 50f
        retinexCompression.value = 0.2f + rng.nextFloat() * 0.6f
        retinexGamma.value = 0.5f + rng.nextFloat() * 0.8f
        saliencyWeight.value = rng.nextFloat() * 0.8f
        enableJointDenoise.value = rng.nextBoolean()
        enableDehaze.value = rng.nextBoolean()
        dehazePatchSize.value = (7 + rng.nextInt(20) * 2).toFloat()
        dehazeOmega.value = 0.7f + rng.nextFloat() * 0.25f
        superResolutionScale.value = if (rng.nextBoolean()) 0f else (2 + rng.nextInt(2)).toFloat()
        artisticEffect.value = listOf("None", "Orton", "Miniature", "Bokeh")[rng.nextInt(4)]
        artisticOrtonBlurRadius.value = (5 + rng.nextInt(30) * 2).toFloat()
        artisticOrtonOpacity.value = 0.2f + rng.nextFloat() * 0.6f
        artisticMiniatureFocusY.value = 0.2f + rng.nextFloat() * 0.6f
        artisticMiniatureBlurHeight.value = 0.2f + rng.nextFloat() * 0.4f
        artisticBokehRadius.value = (5 + rng.nextInt(30) * 2).toFloat()
    }
}
