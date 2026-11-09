package com.kf7mxe.prescent.utils

import com.lightningkite.reactive.core.Signal

enum class DisplayOrientation { Portrait, Landscape }

expect fun displayOrientation(): Signal<DisplayOrientation>
