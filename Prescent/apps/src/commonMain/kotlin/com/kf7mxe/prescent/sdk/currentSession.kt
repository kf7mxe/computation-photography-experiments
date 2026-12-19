package com.kf7mxe.prescent.sdk

import com.lightningkite.kiteui.Log
import com.lightningkite.kiteui.exceptions.*
import com.lightningkite.kiteui.reactive.PersistentProperty
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.lightningserver.LsErrorException
import com.lightningkite.lightningserver.auth.accessToken
import com.lightningkite.reactive.context.invoke
import com.lightningkite.reactive.core.*
import kotlin.coroutines.cancellation.CancellationException


val sessionToken = PersistentProperty<String?>("sessionToken", null)

val currentSession: Reactive<UserSession?> = rememberSuspending {
    val token = sessionToken() ?: return@rememberSuspending null
    val api = selectedApi().api

    val accessToken = api.userAuth.accessToken(token)
    val authApi = api.withMetadata { set("Authorization", accessToken()) }
    try {
        val self = authApi.userAuth.getSelf()

        UserSession(
            api = authApi,
            userId = self._id,
        )
    } catch (e: LsErrorException) {
        if (e.status == 401) {
            // The server rejected the token: clear it so we stop retrying a dead session.
            tokenLog.warn("Session rejected (${e.status}); clearing token", e)
            sessionToken.value = null
        } else {
            tokenLog.warn("Session fetch failed (${e.status}); keeping token", e)
        }
        null
    } catch (e: Exception) {
        // Connectivity problem, not an auth failure: keep the token so the session can recover.
        tokenLog.warn("Session fetch failed (keeping token)", e)
        null
    }
}
private val tokenLog = Log.tag("currentSession.token")

val currentSessionFailed = BasicListenable()
val currentSessionNotNull = remember {
    val result = currentSession()
    if (result == null) {
        currentSessionFailed.invokeAll()
        throw CancellationException("No session found")
    }
    result
}

fun ExceptionHandlersTree.installLoggedOutErrors() {
    this += ExceptionToMessage<LsErrorException>(3.0f) {
        if (it.error.message != "Session has been terminated.") return@ExceptionToMessage null

        currentSessionFailed.invokeAll()
        ExceptionMessage(
            "Logged Out",
            "You have been logged out, you will be redirected to the Landing page.",
        )
    }
}