package com.microsoft.graphrag.query

internal fun loadQueryPrompt(name: String): String =
    checkNotNull(QueryPrompt::class.java.getResourceAsStream("/prompts/query/$name.txt")) {
        "Missing bundled query prompt $name"
    }.bufferedReader().use { it.readText() }

private object QueryPrompt

private val promptField = Regex("""\{\{|}}|\{([a-zA-Z_][a-zA-Z_0-9]*)}""")

/** Expands template fields once, keeping inserted values and escaped literal braces intact. */
internal fun String.renderQueryPrompt(vararg fields: Pair<String, Any>): String {
    val values = fields.toMap()
    return promptField.replace(this) { match ->
        when (match.value) {
            "{{" -> "{"
            "}}" -> "}"
            else -> values[match.groupValues[1]]?.toString() ?: match.value
        }
    }
}
