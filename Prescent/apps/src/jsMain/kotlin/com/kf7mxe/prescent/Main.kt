package com.kf7mxe.prescent

import com.lightningkite.kiteui.navigation.PageNavigator
import com.lightningkite.kiteui.root

fun main() {
    val mainNav = PageNavigator { AutoRoutes }
    GlobalNavigator.main = mainNav
    root(appTheme) {
        app(mainNav, PageNavigator { AutoRoutes })
    }
}
