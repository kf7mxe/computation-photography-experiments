package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.FullscreenPage
import com.kf7mxe.prescent.GlobalNavigator
import com.kf7mxe.prescent.algorithmStore
import com.kf7mxe.prescent.alignmentStore
import com.kf7mxe.prescent.bracketCountStore
import com.kf7mxe.prescent.evOffsetStore
import com.kf7mxe.prescent.focusStepsStore
import com.kf7mxe.prescent.gridStore
import com.kf7mxe.prescent.nightFramesStore
import com.kf7mxe.prescent.photoDeblurStore
import com.kf7mxe.prescent.photoFindPagesStore
import com.kf7mxe.prescent.photoFlashFusionStore
import com.kf7mxe.prescent.photoMergeStore
import com.kf7mxe.prescent.photoSuperZoomStore
import com.kf7mxe.prescent.quadAlgorithmStore
import com.kf7mxe.prescent.quadFramesStore
import com.kf7mxe.prescent.quadSaveDngStore
import com.kf7mxe.prescent.quadSmartSelectStore
import com.kf7mxe.prescent.shakeFixStore
import com.kf7mxe.prescent.timerStore
import com.kf7mxe.prescent.accentStore
import com.kf7mxe.prescent.histogramStore
import com.kf7mxe.prescent.zebrasStore
import com.kf7mxe.prescent.nightVisionStore
import com.kf7mxe.prescent.utils.openAppSettings
import com.kf7mxe.prescent.utils.requestNotificationPermission
import com.lightningkite.kiteui.*
import com.lightningkite.kiteui.models.*
import com.lightningkite.kiteui.navigation.Page
import com.lightningkite.kiteui.reactive.PersistentProperty
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.reactive.context.invoke
import com.lightningkite.reactive.core.Constant
import com.lightningkite.reactive.core.Reactive
import com.lightningkite.reactive.extensions.equalTo

@Routable("/settings")
class SettingsPage : Page, FullscreenPage {
    override val title: Reactive<String> get() = Constant("Settings")

    override fun ElementWriter.CanAddTheme.render() {
        // Claude: the stores hold "true"/"false" strings
        fun ElementWriter.switchRow(label: String, explanation: String, store: PersistentProperty<String>) {
            row {
                expanding.col {
                    text(label)
                    subtext(explanation)
                }
                centered.switch { checked bind store.lens(get = { it.toBoolean() }, modify = { _, v -> v.toString() }) }
            }
        }

        fun ElementWriter.intSlider(label: String, store: PersistentProperty<String>, min: Int, max: Int, default: Int) {
            val number = store.lens(get = { it.toIntOrNull() ?: default }, modify = { _, v -> v.toString() })
            col {
                text { ::content { "$label: ${number()}" } }
                slider {
                    range(min.toFloat(), max.toFloat(), 1f)
                    value bind number.lens(get = { it.toFloat() }, modify = { _, v -> v.toInt() })
                }
            }
        }

        col {
            padded.row {
                button {
                    icon(Icon.arrowBack, "Back")
                    onClick { GlobalNavigator.main.goBack() }
                }
                centered.expanding.h2 { content = "Settings" }
                backgroundJobsChip()
            }

            expanding.scrolling.col {
                card.padded.col {
                    h2 { content = "Photo" }
                    switchRow("Merge burst", "A few quick frames merged into one: less noise, and blurry frames are left out", photoMergeStore)
                    switchRow("Fix shake blur", "Undoes the phone's shake using the gyroscope (when not merging)", photoDeblurStore)
                    switchRow("Super-res zoom", "At 2× and 4×, builds the photo from a burst for real detail", photoSuperZoomStore)
                    switchRow("Flash fusion", "With flash on, keeps the natural light and adds the flash's detail", photoFlashFusionStore)
                    switchRow("Find documents", "Offers to scan when a page is in view", photoFindPagesStore)
                }

                card.padded.col {
                    h2 { content = "HDR" }
                    intSlider("Bracket count", bracketCountStore, 2, 9, 3)
                    val evOffset = evOffsetStore.lens(get = { it.toFloatOrNull() ?: 2.0f }, modify = { _, v -> v.toString() })
                    col {
                        text { ::content { "EV offset: ±${evOffset()}" } }
                        slider {
                            range(0.5f, 4.0f, 0.5f)
                            value bind evOffset
                        }
                    }
                    text("Default look")
                    hdrAlgorithms.chunked(2).forEach { pair ->
                        row {
                            pair.forEach { (name, label) ->
                                expanding.toggleButton {
                                    text(label)
                                    checked bind algorithmStore.equalTo(name)
                                }
                            }
                        }
                    }
                    text("Default alignment")
                    row {
                        listOf("MTB", "ECC", "Feature", "Skip").forEach { opt ->
                            expanding.toggleButton {
                                text(opt)
                                checked bind alignmentStore.equalTo(opt)
                            }
                        }
                    }
                    switchRow("Fix shake blur", "Undoes the phone's shake in each bracket before merging", shakeFixStore)
                }

                card.padded.col {
                    h2 { content = "Night" }
                    intSlider("Frames per shot", nightFramesStore, 4, 16, 8)
                }

                card.padded.col {
                    h2 { content = "Depth" }
                    intSlider("Focus sweep steps", focusStepsStore, 3, 12, 6)
                }

                card.padded.col {
                    h2 { content = "Full-res sensor" }
                    subtext("Used when Full-res is on in Photo, HDR or Night: the photo is built from the sensor's RAW frames instead of the camera's processed ones.")
                    QuadBayerAlgorithm.entries.forEach { algo ->
                        toggleButton {
                            col {
                                text(algo.label)
                                subtext(algo.description)
                            }
                            checked bind quadAlgorithmStore.equalTo(algo.name)
                        }
                    }
                    text("RAW frames per shot")
                    row {
                        listOf("1", "2", "3").forEach { n ->
                            expanding.toggleButton { text(n); checked bind quadFramesStore.equalTo(n) }
                        }
                    }
                    switchRow("Smart frame selection", "Leaves out blurry frames before merging", quadSmartSelectStore)
                    switchRow("Also save DNG", "Keeps the merged RAW for editing elsewhere (Photo only)", quadSaveDngStore)
                }

                card.padded.col {
                    h2 { content = "Camera" }
                    switchRow("Grid and level", "Shows rule-of-thirds lines and a level over the viewfinder", gridStore)
                    switchRow("Histogram", "Shows how the picture's brightness is spread, from shadows to highlights", histogramStore)
                    switchRow("Zebras", "Stripes areas so bright they'll turn pure white", zebrasStore)
                    text("Self-timer")
                    row {
                        listOf("0" to "Off", "3" to "3 s", "10" to "10 s").forEach { (seconds, label) ->
                            expanding.toggleButton { text(label); checked bind timerStore.equalTo(seconds) }
                        }
                    }
                }

                card.padded.col {
                    h2 { content = "Appearance" }
                    text("Night vision")
                    row {
                        listOf("off" to "Off", "auto" to "Astro & trails", "always" to "Always").forEach { (value, label) ->
                            expanding.toggleButton { text(label); checked bind nightVisionStore.equalTo(value) }
                        }
                    }
                    subtext("Turns the screen dim red, which keeps your eyes used to the dark while shooting the night sky.")
                    text("Accent colour")
                    row {
                        accentColours.forEach { (_, hex) ->
                            sizeConstraints(width = 3.rem, height = 3.rem).themed(ThemeDerivation {
                                it.copy(id = "swatch$hex", background = Color.fromHexString(hex), foreground = Color.black,
                                    cornerRadii = CornerRadii.Fixed(1.5.rem)).withBack
                            }).button {
                                centered.text { ::content { if (accentStore() == hex) "✓" else "" } }
                                onClick { accentStore.value = hex }
                            }
                        }
                    }
                    subtext { ::content { accentColours.firstOrNull { it.second == accentStore() }?.first ?: "" } }
                }

                card.padded.col {
                    h2 { content = "Notifications" }
                    row {
                        expanding.col {
                            text("When processing finishes")
                            subtext("Tells you a photo is ready if you left the app while it was processing")
                        }
                        centered.button {
                            text("Allow")
                            // Claude: once refused twice, Android no longer asks, so the system page is the only way
                            onClick { if (!requestNotificationPermission()) openAppSettings() }
                        }
                    }
                }

                card.padded.col {
                    h2 { content = "Storage" }
                    subtext("Space used by raw sets kept for re-editing, and how long they're kept")
                    button {
                        text("Manage storage")
                        onClick { GlobalNavigator.main.navigate(StoragePage()) }
                    }
                }

                card.padded.col {
                    h2 { content = "About" }
                    text("Prescent — Computational Photography")
                    subtext("HDR, Night Sight, Focus Stacking & more")
                }
            }
        }
    }
}

private val accentColours = listOf(
    "Amber" to "#FFB300",
    "Teal" to "#26C6DA",
    "Blue" to "#8AB4F8",
    "Green" to "#66BB6A",
    "Red" to "#EF5350",
    "Purple" to "#B388FF",
)
