package com.microsoft.graphrag.query

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/** DRIFT exploration graph with the node and edge fields used by Python GraphRAG. */
@Serializable
data class DriftGraph(
    val nodes: List<DriftGraphNode>,
    val edges: List<DriftGraphEdge>,
) {
    val contextByQuery: Map<String, Map<String, List<Map<String, String>>>>
        get() = nodes.filter { it.metadata.contextData.isNotEmpty() }.associate { it.query to it.metadata.contextData }

    fun toJson(): String = json.encodeToString(serializer(), this)

    private companion object {
        val json =
            Json {
                encodeDefaults = true
                prettyPrint = true
            }
    }
}

@Serializable
data class DriftGraphNode(
    val query: String,
    val answer: String?,
    val score: Double?,
    val metadata: DriftGraphMetadata,
    val id: Int,
)

@Serializable
data class DriftGraphEdge(
    val source: Int,
    val target: Int,
    val weight: Double = 1.0,
)

@Serializable
data class DriftGraphMetadata(
    @SerialName("context_data") val contextData: Map<String, List<Map<String, String>>> = emptyMap(),
    @SerialName("context_text") val contextText: String = "",
    @SerialName("llm_calls") val llmCalls: Int = 0,
    @SerialName("prompt_tokens") val promptTokens: Int = 0,
    @SerialName("output_tokens") val outputTokens: Int = 0,
)
