package com.microsoft.graphrag

/** Returns a Unicode-safe prefix accepted by the supplied rendered-text budget. */
internal fun fittingPrefix(
    text: String,
    fits: (String) -> Boolean,
): String {
    if (fits(text)) return text
    var low = 0
    var high = text.codePointCount(0, text.length)
    while (low < high) {
        val middle = low + (high - low + 1) / 2
        val end = text.offsetByCodePoints(0, middle)
        if (fits(text.substring(0, end))) low = middle else high = middle - 1
    }
    return text.substring(0, text.offsetByCodePoints(0, low))
}
