package com.microsoft.graphrag.prompts

import com.microsoft.graphrag.query.loadQueryPrompt
import com.microsoft.graphrag.query.renderQueryPrompt
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertEquals

class QueryPromptParityTest {
    @Test
    fun `bundled query prompts match the Python templates`() {
        val root = Path.of("../packages/graphrag/graphrag")
        val cases =
            listOf(
                PromptCase("basic_search_system_prompt", "BASIC_SEARCH_SYSTEM_PROMPT"),
                PromptCase("local_search_system_prompt", "LOCAL_SEARCH_SYSTEM_PROMPT"),
                PromptCase("global_search_map_system_prompt", "MAP_SYSTEM_PROMPT"),
                PromptCase("global_search_reduce_system_prompt", "REDUCE_SYSTEM_PROMPT"),
                PromptCase(
                    "global_search_general_knowledge_prompt",
                    "GENERAL_KNOWLEDGE_INSTRUCTION",
                    "global_search_knowledge_system_prompt",
                ),
                PromptCase("drift_search_system_prompt", "DRIFT_LOCAL_SYSTEM_PROMPT"),
                PromptCase("drift_search_reduce_system_prompt", "DRIFT_REDUCE_PROMPT", "drift_search_system_prompt"),
                PromptCase("drift_search_primer_system_prompt", "DRIFT_PRIMER_PROMPT", "drift_search_system_prompt"),
                PromptCase("question_gen_system_prompt", "QUESTION_SYSTEM_PROMPT"),
                PromptCase("global_search_rating_system_prompt", "RATE_QUERY", "rate_prompt", "query/context_builder"),
            )
        for (case in cases) {
            val source = Files.readString(root.resolve("${case.directory}/${case.module}.py"))
            val template = source.substringAfter("${case.variable} = \"\"\"").substringBefore("\"\"\"")
            assertEquals(template.trimEnd(), loadQueryPrompt(case.resource).trimEnd(), case.variable)
        }
    }

    @Test
    fun `prompt fields are expanded once and escaped braces remain literal`() {
        val template = "{context_data} :: {{response_type}} :: {{{response_type}}} :: {{\"score\": 1}}"
        assertEquals(
            "{response_type} {{content}} :: {response_type} :: {Markdown} :: {\"score\": 1}",
            template.renderQueryPrompt("context_data" to "{response_type} {{content}}", "response_type" to "Markdown"),
        )
    }

    private data class PromptCase(
        val resource: String,
        val variable: String,
        val module: String = resource,
        val directory: String = "prompts/query",
    )
}
