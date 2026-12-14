package com.microsoft.graphrag.query

import java.nio.file.Files
import java.nio.file.Path

internal class QueryEnvironment(
    root: Path,
    private val environment: (String) -> String? = System::getenv,
) {
    private val dotenv by lazy {
        val file = root.resolve(".env")
        if (Files.isRegularFile(file)) {
            Files
                .readAllLines(file)
                .mapNotNull { line ->
                    val assignment = line.trim().removePrefix("export ")
                    val key = assignment.substringBefore('=').trim()
                    if (!VARIABLE_NAME.matches(key) || '=' !in assignment) return@mapNotNull null
                    val raw = assignment.substringAfter('=').trim()
                    val value =
                        if (raw.startsWith('"') || raw.startsWith('\'')) {
                            val quote = raw.first()
                            val end = raw.indexOf(quote, 1)
                            require(end > 0 && raw.substring(end + 1).trim().let { it.isEmpty() || it.startsWith('#') }) {
                                "Invalid quoted .env assignment for $key"
                            }
                            raw.substring(1, end)
                        } else {
                            raw.split(Regex("""\s+#"""), limit = 2).first()
                        }
                    key to value
                }.toMap()
        } else {
            emptyMap()
        }
    }

    fun lookup(name: String): String? = environment(name) ?: dotenv[name]

    fun expand(value: String): String =
        VARIABLE.replace(value) { match ->
            val name = match.groupValues[1].ifEmpty { match.groupValues[2] }
            lookup(name) ?: error("Undefined environment variable: $name")
        }

    private companion object {
        val VARIABLE_NAME = Regex("[A-Za-z_][A-Za-z0-9_]*")
        val VARIABLE = Regex("""\$(?:\{([A-Za-z_][A-Za-z0-9_]*)}|([A-Za-z_][A-Za-z0-9_]*))""")
    }
}

internal fun findSettings(
    root: Path,
    explicitPath: Path?,
): Path? {
    if (explicitPath != null) {
        val path = explicitPath.toAbsolutePath().normalize()
        require(Files.isRegularFile(path)) { "Config file not found: $path" }
        return path
    }
    return listOf("settings.yaml", "settings.yml", "settings.json")
        .map(root::resolve)
        .firstOrNull(Files::isRegularFile)
}
