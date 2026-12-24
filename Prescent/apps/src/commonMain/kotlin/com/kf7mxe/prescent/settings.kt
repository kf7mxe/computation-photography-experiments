package com.kf7mxe.prescent

import com.lightningkite.kiteui.reactive.PersistentProperty

val bracketCountStore = PersistentProperty("settings_bracketCount", "3")
val evOffsetStore = PersistentProperty("settings_evOffset", "2.0")
val algorithmStore = PersistentProperty("settings_algorithm", "Mertens")
val alignmentStore = PersistentProperty("settings_alignment", "MTB")

// Enhancement toggle persistence
val smartFrameSelectionStore = PersistentProperty("settings_smartFrameSelection", "false")
val hotPixelFixStore = PersistentProperty("settings_hotPixelFix", "false")
val shakeFixStore = PersistentProperty("settings_shakeFix", "true")
val caCorrectionStore = PersistentProperty("settings_caCorrection", "false")
val lensCorrectionStore = PersistentProperty("settings_lensCorrection", "false")
val smartNRStore = PersistentProperty("settings_smartNR", "false")
val contrastSharpeningStore = PersistentProperty("settings_contrastSharpening", "false")
val jointDenoiseStore = PersistentProperty("settings_jointDenoise", "false")
val dehazeStore = PersistentProperty("settings_dehaze", "false")

// Claude: off by default; it only helps rooms shot with the phone drifting, and can bend blank walls
val sphereParallaxStore = PersistentProperty("settings_sphereParallax", false)

// Photo mode's automatic steps, each on by default
val photoMergeStore = PersistentProperty("settings_photoMerge", "true")
val photoDeblurStore = PersistentProperty("settings_photoDeblur", "true")
val photoSuperZoomStore = PersistentProperty("settings_photoSuperZoom", "true")
val photoFlashFusionStore = PersistentProperty("settings_photoFlashFusion", "true")
val photoFindPagesStore = PersistentProperty("settings_photoFindPages", "true")

// Full-res sensor (Quad Bayer RAW) capture, offered in Photo, HDR and Night
val fullResStore = PersistentProperty("settings_fullRes", "false")
val quadAlgorithmStore = PersistentProperty("settings_quadAlgorithm", "FULL_REMOSAIC")
val quadFramesStore = PersistentProperty("settings_quadFrames", "3")
val quadSaveDngStore = PersistentProperty("settings_quadSaveDng", "false")
val quadSmartSelectStore = PersistentProperty("settings_quadSmartSelect", "false")

// Camera screen choices, remembered between launches
val captureModeStore = PersistentProperty("settings_captureMode", "hdr")
val nightKindStore = PersistentProperty("settings_nightKind", "night")
val depthKindStore = PersistentProperty("settings_depthKind", "focus")
val sphereKindStore = PersistentProperty("settings_sphereKind", "sphere")
val nightFramesStore = PersistentProperty("settings_nightFrames", "8")
val focusStepsStore = PersistentProperty("settings_focusSteps", "6")
val gridStore = PersistentProperty("settings_grid", "false")
val timerStore = PersistentProperty("settings_timer", "0")
val accentStore = PersistentProperty("settings_accent", "#FFB300")
// Claude: "auto" turns night vision on in Astro and Star trails only
val nightVisionStore = PersistentProperty("settings_nightVision", "auto")
val histogramStore = PersistentProperty("settings_histogram", "false")
val zebrasStore = PersistentProperty("settings_zebras", "false")
val tourSeenStore = PersistentProperty("settings_tourSeen", "false")
val hdrLooksStore = PersistentProperty("settings_hdrLooks", "{}")
val nightLooksStore = PersistentProperty("settings_nightLooks", "{}")
// Claude: days to keep raw capture sets; "0" keeps them until deleted
val retentionDaysStore = PersistentProperty("settings_retentionDays", "30")

// Photo mode's camera-bar toggles: a DNG alongside each photo, and the manual Pro controls
val photoRawStore = PersistentProperty("settings_photoRaw", "false")
val photoProStore = PersistentProperty("settings_photoPro", "false")

// Claude: whether the one-time "notify when processing finishes" prompt has been shown
val notificationsAskedStore = PersistentProperty("settings_notificationsAsked", false)
