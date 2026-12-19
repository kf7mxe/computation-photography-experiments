package com.kf7mxe.prescent.views

import com.lightningkite.kiteui.Routable
import com.lightningkite.kiteui.navigation.Page
import com.lightningkite.kiteui.navigation.pageNavigator
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.centered
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.kiteui.views.direct.activityIndicator
import com.kf7mxe.prescent.FullscreenPage
import com.lightningkite.reactive.core.Constant
import com.lightningkite.reactive.core.Reactive
import kotlinx.coroutines.launch

@Routable("/")
class LandingPage : Page, FullscreenPage {
    override val title: Reactive<String> get() = Constant("Loading")
    override fun ElementWriter.CanAddTheme.render() {
        // Camera-first entry: the login gate stays disabled until the backend auth lands.
        launch {
            context.pageNavigator.reset(CameraPage())
        }
        frame {
            centered.activityIndicator()
        }
    }
}