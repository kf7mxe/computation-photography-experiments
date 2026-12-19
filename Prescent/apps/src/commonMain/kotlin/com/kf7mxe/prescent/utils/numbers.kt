package com.kf7mxe.prescent.utils

import kotlin.math.abs

fun Float.fmt(): String {
    // Round to one decimal without the frac ever reaching 10 (e.g. 0.96 must print "1.0", not "0.10").
    val rounded = (abs(this) * 10f + 0.5f).toInt()
    val sign = if (this < 0) "-" else ""
    return "$sign${rounded / 10}.${rounded % 10}"
}

fun Int.fmt(): String = toString()
