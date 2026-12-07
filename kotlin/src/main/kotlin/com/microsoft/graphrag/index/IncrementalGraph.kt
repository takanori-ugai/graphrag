package com.microsoft.graphrag.index

import java.util.Locale

/** Merge the raw graph and its provenance before rebuilding summaries, communities, and derived vectors. */
internal fun mergeGraph(
    previous: GraphExtractResult,
    delta: GraphExtractResult,
): GraphExtractResult {
    val oldIdByName = previous.entities.associate { it.name.uppercase(Locale.ROOT) to it.id }
    val idRemap = delta.entities.associate { it.id to (oldIdByName[it.name.uppercase(Locale.ROOT)] ?: it.id) }
    val entities =
        (previous.entities + delta.entities.map { it.copy(id = idRemap.getValue(it.id)) })
            .groupBy { it.id }
            .values
            .map { rows ->
                val first = rows.first()
                first.copy(
                    type = rows.firstOrNull { it.type.isNotBlank() }?.type.orEmpty(),
                    sourceChunkId = mergeChunkIds(rows.map { it.sourceChunkId }),
                    description = mergeDescriptions(rows.map { it.description }),
                    textUnitIds = rows.flatMap { it.textUnitIds }.distinct(),
                    communityIds = emptyList(),
                )
            }
    val newEdges =
        delta.relationships.map { edge ->
            edge.copy(sourceId = idRemap[edge.sourceId] ?: edge.sourceId, targetId = idRemap[edge.targetId] ?: edge.targetId)
        }
    val relationships =
        (previous.relationships + newEdges)
            .groupBy { edge ->
                if (edge.type == "CO_OCCURRENCE" && edge.sourceId > edge.targetId) {
                    edge.targetId to edge.sourceId
                } else {
                    edge.sourceId to edge.targetId
                }
            }.values
            .map { rows ->
                val first = rows.first()
                first.copy(
                    sourceChunkId = mergeChunkIds(rows.map { it.sourceChunkId }),
                    description = mergeDescriptions(rows.map { it.description }),
                    textUnitIds = rows.flatMap { it.textUnitIds }.distinct(),
                    weight = rows.sumOf { it.weight ?: 1.0 },
                )
            }
    return GraphExtractResult(entities, relationships)
}

private fun mergeChunkIds(ids: List<String>): String =
    ids
        .flatMap { it.split(",").map(String::trim) }
        .filter(String::isNotEmpty)
        .distinct()
        .joinToString(", ")

private fun mergeDescriptions(descriptions: List<String?>): String? =
    descriptions
        .filterNotNull()
        .filter(String::isNotBlank)
        .distinct()
        .joinToString("\n")
        .takeIf(String::isNotBlank)
