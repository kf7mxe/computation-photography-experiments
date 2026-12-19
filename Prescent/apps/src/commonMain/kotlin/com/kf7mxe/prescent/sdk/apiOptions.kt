package com.kf7mxe.prescent.sdk

import com.lightningkite.kiteui.reactive.PersistentProperty
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.lightningserver.networking.BulkFetcher
import kotlin.time.Duration.Companion.seconds
import kotlinx.serialization.Serializable


@Serializable
enum class ApiOption(val apiName: String, val http: String, val ws: String) {
    SameServer("Same Server", "/api", "/api"),
    Local("Local", "http://localhost:8081", "ws://localhost:8081"),
    ;

    // A fresh fetcher per access so switching selectedApi never reuses stale connections.
    val baseFetcher
        get() = BulkFetcher(
            httpBulk = "$http/meta/bulk",
            wsMultiplex = "$ws?path=/multiplex",
            pingTime = 30.seconds,
        )
    val api get() = LiveApi(baseFetcher)
    fun next(): ApiOption = ApiOption.entries[(ordinal + 1) % ApiOption.entries.size]
}

val selectedApi = PersistentProperty<ApiOption>("apiOption", getDefaultServerBackend())

expect fun getDefaultServerBackend(): ApiOption