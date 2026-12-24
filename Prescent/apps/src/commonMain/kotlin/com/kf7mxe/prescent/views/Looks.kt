package com.kf7mxe.prescent.views

import com.lightningkite.kiteui.models.*
import com.lightningkite.kiteui.reactive.PersistentProperty
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.kiteui.views.l2.dialog
import com.lightningkite.reactive.context.invoke
import com.lightningkite.reactive.context.reactive
import com.lightningkite.reactive.core.Signal
import kotlinx.serialization.KSerializer
import kotlinx.serialization.builtins.MapSerializer
import kotlinx.serialization.builtins.serializer
import kotlinx.serialization.json.Json

/**
 * Writes a row of saved looks, kept in [store] as JSON: tapping a look passes its settings to [apply],
 * "Save look" stores the [current] settings under a name, and "Manage" deletes looks.
 */
fun <T> ViewWriter.looksRow(store: PersistentProperty<String>, serializer: KSerializer<T>, current: () -> T, apply: (T) -> Unit) {
    val mapSerializer = MapSerializer(String.serializer(), serializer)
    // Claude: a look saved by an older version may no longer decode; that just drops the saved looks
    fun looks(): Map<String, T> = try { Json.decodeFromString(mapSerializer, store.value) } catch (e: Exception) { emptyMap() }
    fun save(looks: Map<String, T>) { store.value = Json.encodeToString(mapSerializer, looks) }
    val names = Signal(emptyList<String>())
    reactive { store(); names.value = looks().keys.sorted() }

    scrollingHorizontally.row {
        forEach(names) { name ->
            button {
                text(name)
                onClick { looks()[name]?.let(apply) }
            }
        }
        button {
            text("＋ Save look")
            onClick {
                val name = Signal("")
                context.dialog { close ->
                    card.padded.col {
                        h3("Save this look")
                        fieldTheme.textInput { hint = "Name, like Moody sunset"; content bind name }
                        row {
                            expanding.button { text("Cancel"); onClick { close() } }
                            expanding.important.button {
                                text("Save")
                                ::enabled { name().isNotBlank() }
                                onClick { save(looks() + (name.value.trim() to current())); close() }
                            }
                        }
                    }
                }
            }
        }
        shownWhen { names().isNotEmpty() }.button {
            text("Manage")
            onClick {
                context.dialog { close ->
                    card.padded.col {
                        h3("Saved looks")
                        forEach(names) { name ->
                            row {
                                centered.expanding.text(name)
                                button {
                                    icon(Icon.delete, "Delete $name")
                                    onClick { save(looks() - name) }
                                }
                            }
                        }
                        button { text("Done"); onClick { close() } }
                    }
                }
            }
        }
    }
}
