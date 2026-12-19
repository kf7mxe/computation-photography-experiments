package com.kf7mxe.prescent.views

import com.lightningkite.kiteui.Log
import com.lightningkite.kiteui.Routable
import com.lightningkite.kiteui.navigation.Page
import com.lightningkite.kiteui.navigation.pageNavigator
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.kf7mxe.prescent.sdk.currentSession
import com.kf7mxe.prescent.sdk.sessionToken
import com.lightningkite.reactive.context.invoke
import com.lightningkite.reactive.context.reactive
import com.lightningkite.reactive.core.Constant
import com.lightningkite.reactive.core.Reactive

@Routable("/dashboard")
class HomePage : Page {
    override val title: Reactive<String> get() = Constant("Home")
    override fun ElementWriter.CanAddTheme.render() {
        reactive {
            if (currentSession() == null)
                context.pageNavigator.reset(LandingPage())
        }

        col {
            centered.h2("Welcome to your home page")

            expanding.space()

            important.buttonTheme.button {
                centered.text("Logout")
                onClick {
                    try {
                        currentSession()?.api?.userAuth?.terminateSession()
                    } catch (e: Exception) {
                        Log.tag("HomeScreen").warn("terminateSession failed", e)
                    } finally {
                        sessionToken set null
                        context.pageNavigator.reset(LoginPage())
                    }
                }
            }
        }
    }
}