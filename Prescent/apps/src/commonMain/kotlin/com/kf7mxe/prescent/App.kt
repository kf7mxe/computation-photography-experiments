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

val defaultTheme = Theme.flat2("default", Angle(0.55f))// brandBasedExperimental("bsa", normalBack = Color.white)
val appTheme = Signal(defaultTheme)

fun ViewWriter.app(navigator: PageNavigator, dialog: PageNavigator) {
    context.exceptionHandlers.installSmartHandlers()
    context.exceptionHandlers.installLsError()
    context.exceptionHandlers.installLoggedOutErrors()

    checkAppVersion()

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


