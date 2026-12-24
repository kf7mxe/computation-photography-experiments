package com.kf7mxe.prescent.views

import com.kf7mxe.prescent.FullscreenPage
import com.kf7mxe.prescent.GlobalNavigator
import com.kf7mxe.prescent.retentionDaysStore
import com.kf7mxe.prescent.utils.StorageUse
import com.kf7mxe.prescent.utils.clearStorage
import com.kf7mxe.prescent.utils.storageUse
import com.lightningkite.kiteui.*
import com.lightningkite.kiteui.models.*
import com.lightningkite.kiteui.navigation.Page
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.kiteui.views.l2.dialog
import com.lightningkite.reactive.context.invoke
import com.lightningkite.reactive.core.Constant
import com.lightningkite.reactive.core.Reactive
import com.lightningkite.reactive.core.Signal
import com.lightningkite.reactive.extensions.equalTo
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

@Routable("/storage")
class StoragePage : Page, FullscreenPage {
    override val title: Reactive<String> get() = Constant("Storage")

    private val usage = Signal(emptyList<StorageUse>())
    private val loading = Signal(true)

    // Claude: adding up thousands of sphere frames takes a moment, so it stays off the main thread
    private suspend fun refresh() {
        usage.value = withContext(Dispatchers.Default) { storageUse() }
        loading.value = false
    }

    override fun ElementWriter.CanAddTheme.render() {
        col {
            load { refresh() }
            padded.row {
                button {
                    icon(Icon.arrowBack, "Back")
                    onClick { GlobalNavigator.main.goBack() }
                }
                centered.expanding.h2 { content = "Storage" }
            }
            expanding.scrolling.col {
                card.padded.col {
                    h3("Keep raw sets for")
                    row {
                        listOf("7" to "7 days", "30" to "30 days", "90" to "90 days", "0" to "Always").forEach { (days, label) ->
                            expanding.toggleButton { text(label); checked bind retentionDaysStore.equalTo(days) }
                        }
                    }
                    subtext("Raw sets are the frames a photo was made from, kept so you can re-edit it. Finished photos in your gallery are never touched. Sets marked \"Keep forever\" in the Gallery are always kept.")
                }

                card.padded.col {
                    row {
                        centered.expanding.h3("Space used")
                        centered.text { ::content { if (loading()) "" else formatBytes(usage().sumOf { it.bytes }) } }
                    }
                    centered.shownWhen { loading() }.activityIndicator()
                    forEach(usage) { use ->
                        row {
                            expanding.col {
                                text(use.label)
                                subtext("${formatBytes(use.bytes)} · ${use.count} item${if (use.count == 1) "" else "s"}")
                            }
                            centered.button {
                                // Claude: these folders hold the files background processing is still reading
                                val inUse = use.folder == "photo" || use.folder == "cache"
                                ::enabled { use.bytes > 0 && !(inUse && backgroundJobs() > 0) }
                                text("Clear")
                                onClick {
                                    dialog { close ->
                                        card.padded.col {
                                            h3("Clear ${use.label}?")
                                            text("Sets marked Keep forever stay. This can't be undone.")
                                            row {
                                                expanding.button { text("Cancel"); onClick { close() } }
                                                expanding.danger.button {
                                                    text("Clear")
                                                    onClick {
                                                        withContext(Dispatchers.Default) { clearStorage(use.folder) }
                                                        close()
                                                        refresh()
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/** Returns [bytes] as a short size such as "840 KB" or "1.2 GB". */
private fun formatBytes(bytes: Long): String = when {
    bytes >= 1_000_000_000 -> "${(bytes / 100_000_000) / 10.0} GB"
    bytes >= 1_000_000 -> "${bytes / 1_000_000} MB"
    bytes >= 1_000 -> "${bytes / 1_000} KB"
    else -> "$bytes B"
}
