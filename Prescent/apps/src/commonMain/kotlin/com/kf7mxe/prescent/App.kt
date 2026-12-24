package com.kf7mxe.prescent

import com.lightningkite.kiteui.exceptions.installLsError
import com.lightningkite.kiteui.exceptions.installSmartHandlers
import com.lightningkite.kiteui.models.*
import com.lightningkite.kiteui.navigation.PageNavigator
import com.lightningkite.kiteui.views.ViewWriter
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.kiteui.views.l2.appNav
import com.lightningkite.kiteui.views.l2.dialog
import com.kf7mxe.prescent.views.*
import com.kf7mxe.prescent.sdk.installLoggedOutErrors
import com.kf7mxe.prescent.views.GalleryPage
import com.kf7mxe.prescent.views.HomePage
import com.kf7mxe.prescent.views.checkAppVersion
import com.lightningkite.reactive.context.invoke
import com.lightningkite.reactive.core.Signal
import com.lightningkite.reactive.context.reactive
import com.kf7mxe.prescent.utils.setNightVision

// Claude: true black so the camera preview stands out and OLED pixels switch off, with an amber accent like a camera's
// focus and record lights
fun prescentTheme(accentHex: String): Theme = Theme.clean(
    id = "prescent$accentHex",
    background = Color.black,
    accent = Color.fromHexString(accentHex),
)
val appTheme = Signal(prescentTheme(accentStore.value))

fun ViewWriter.app(navigator: PageNavigator, dialog: PageNavigator) {
    context.exceptionHandlers.installSmartHandlers()
    context.exceptionHandlers.installLsError()
    context.exceptionHandlers.installLoggedOutErrors()

    checkAppVersion()
    reactive { appTheme.value = prescentTheme(accentStore()) }
    reactive {
        val page = navigator.currentPage()
        val nightSky = page is CameraPage && page.activeMode() in listOf("astro", "startrail")
        setNightVision(nightVisionStore() == "always" || (nightVisionStore() == "auto" && nightSky))
    }

    return appNav(navigator) {
        appName = "Prescent"
        ::navItems {
            listOf(
                NavLink(title = "Camera", icon = Icon.home) { CameraPage() },
                NavLink(title = "Gallery", icon = Icon.list) { GalleryPage() },
            )
        }

        ::exists {
            navigator.currentPage() !is FullscreenPage
        }
    }
}

interface FullscreenPage


