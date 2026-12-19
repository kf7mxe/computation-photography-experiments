package com.kf7mxe.prescent

import com.lightningkite.kiteui.navigation.PageNavigator
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.kiteui.views.direct.TextInput
import com.lightningkite.kiteui.views.setup
import com.lightningkite.lightningserver.*
import com.lightningkite.lightningserver.sessions.*
import com.lightningkite.services.data.*
import com.lightningkite.services.database.*
import com.lightningkite.services.files.*
import kotlin.uuid.Uuid
import platform.UIKit.UIViewController


fun root(viewController: UIViewController, mainNav: PageNavigator, dialogNav: PageNavigator) {
    GlobalNavigator.main = mainNav
    viewController.setup(appTheme) { app(mainNav, dialogNav) }
}
