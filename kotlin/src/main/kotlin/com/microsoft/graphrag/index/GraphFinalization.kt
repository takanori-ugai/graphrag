package com.microsoft.graphrag.index

import java.nio.charset.StandardCharsets
import java.util.UUID

/** Finalize degree, source references and display identifiers after extraction or an update. */
internal fun finalizeIndexGraph(context: PipelineRunContext): WorkflowResult {
    val entities = context.state.getList<Entity>("entities")
    val relationships = context.state.getList<Relationship>("relationships")
    val validIds = entities.mapTo(hashSetOf()) { it.id }
    val edges = relationships.filter { it.sourceId in validIds && it.targetId in validIds }
    val unique = edges.mapTo(hashSetOf()) { minOf(it.sourceId, it.targetId) to maxOf(it.sourceId, it.targetId) }
    val degrees = (unique.map { it.first } + unique.map { it.second }).groupingBy { it }.eachCount()
    val previousEntities =
        context.previousState
            ?.getList<Entity>("entities")
            .orEmpty()
            .associateBy { it.id }
    val previousEdges =
        context.previousState
            ?.getList<Relationship>("relationships")
            .orEmpty()
            .associateBy { it.sourceId to it.targetId }
    var entityShortId = (previousEntities.values.mapNotNull { it.shortId?.toLongOrNull() }.maxOrNull() ?: -1L) + 1
    var edgeShortId = (previousEdges.values.mapNotNull { it.shortId?.toLongOrNull() }.maxOrNull() ?: -1L) + 1
    context.state["entities"] =
        entities.map {
            it.copy(
                rank = (degrees[it.id] ?: 0).toDouble(),
                shortId = previousEntities[it.id]?.shortId?.takeIf { id -> id.toLongOrNull() != null } ?: (entityShortId++).toString(),
            )
        }
    context.state["relationships"] =
        edges.map {
            val previous = previousEdges[it.sourceId to it.targetId]
            it.copy(
                id = previous?.id ?: stableIndexId("relationship", it.sourceId, it.targetId),
                rank = (degrees.getValue(it.sourceId) + degrees.getValue(it.targetId)).toDouble(),
                shortId = previous?.shortId?.takeIf { id -> id.toLongOrNull() != null } ?: (edgeShortId++).toString(),
            )
        }
    return WorkflowResult(result = "Graph identifiers and degrees finalized")
}

internal fun stableIndexId(vararg parts: String): String =
    UUID.nameUUIDFromBytes(parts.joinToString("") { "${it.length}:$it" }.toByteArray(StandardCharsets.UTF_8)).toString()
