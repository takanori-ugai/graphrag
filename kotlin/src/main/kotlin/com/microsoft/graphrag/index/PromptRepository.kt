package com.microsoft.graphrag.index

import io.github.oshai.kotlinlogging.KotlinLogging
import java.nio.file.Files
import java.nio.file.Path

/** Resolves configured prompts, project-local tuned prompts, and bundled JSON-compatible defaults. */
class PromptRepository(
    private val root: Path? = null,
    private val configured: Map<String, String> = emptyMap(),
) {
    fun loadExtractGraphPrompt(): String = load("extract_graph.txt", "extract_graph.txt") { "{input_text}" in it && "{entity_types}" in it }

    fun loadCommunityReportPrompt(textOnly: Boolean = false): String =
        load(if (textOnly) "community_report_text.txt" else "community_report_graph.txt", "community_report.txt") {
            "{input_text}" in it && "{max_report_length}" in it
        }

    fun loadSummarizeDescriptionsPrompt(): String =
        load("summarize_descriptions.txt", "summarize_descriptions.txt") { "{description_list}" in it && "{entity_name}" in it }

    fun loadExtractClaimsPrompt(): String =
        load("extract_claims.txt", "extract_claims.txt") { "{input_text}" in it && "{tuple_delimiter}" !in it }

    private fun load(
        file: String,
        bundled: String,
        compatible: (String) -> Boolean,
    ): String {
        val path =
            root?.let {
                val primary = it.resolve(configured[file] ?: "prompts/$file")
                if (file == "community_report_text.txt" && !Files.isRegularFile(primary)) {
                    it.resolve(configured["community_report_graph.txt"] ?: "prompts/community_report_graph.txt")
                } else {
                    primary
                }
            }
        if (path != null && Files.isRegularFile(path)) {
            val prompt = Files.readString(path)
            if (compatible(prompt)) return prompt
            logger.warn { "Prompt at $path uses placeholders incompatible with Kotlin indexing. Using the bundled template." }
        }
        return checkNotNull(javaClass.classLoader.getResourceAsStream("prompts/index/$bundled")) {
            "Bundled prompt not found: $bundled"
        }.bufferedReader().use { it.readText() }
    }

    private companion object {
        val logger = KotlinLogging.logger {}
    }
}
