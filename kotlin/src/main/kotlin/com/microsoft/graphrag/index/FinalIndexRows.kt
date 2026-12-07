package com.microsoft.graphrag.index

import java.time.LocalDate
import java.time.ZoneOffset

internal data class FinalCommunity(
    val id: Int,
    val level: Int,
    val parent: Int,
    val children: List<Int>,
    val entities: List<String>,
    val relationships: List<String>,
    val textUnits: List<String>,
    val period: String,
)

internal fun finalCommunities(
    assignments: List<CommunityAssignment>,
    hierarchy: Map<Int, Int>,
    relationships: List<Relationship>,
): List<FinalCommunity> {
    val date = LocalDate.now(ZoneOffset.UTC).toString()
    val membership = assignments.groupBy({ it.entityId }, { it.communityId }).mapValues { it.value.toHashSet() }
    val edges = mutableMapOf<Int, MutableList<Relationship>>()
    for (relationship in relationships) {
        val source = membership[relationship.sourceId].orEmpty()
        val target = membership[relationship.targetId].orEmpty()
        source.filter { it in target }.forEach { edges.getOrPut(it) { mutableListOf() }.add(relationship) }
    }
    val children = hierarchy.entries.groupBy({ it.value }, { it.key })
    val levels = mutableMapOf<Int, Int>()
    return assignments.groupBy({ it.communityId }, { it.entityId }).toSortedMap().map { (id, entities) ->
        val parent = hierarchy[id] ?: -1
        val level = levels[parent]?.plus(1) ?: 0
        levels[id] = level
        val links = edges[id].orEmpty()
        FinalCommunity(
            id,
            level,
            parent,
            children[id].orEmpty().sorted(),
            entities.distinct().sorted(),
            links.mapNotNull { it.id }.distinct().sorted(),
            links.flatMap { it.textUnitIds }.distinct().sorted(),
            date,
        )
    }
}

internal fun Claim.covariateId(): String =
    stableIndexId("claim", textUnitId.orEmpty(), subject, `object`, claimType, status, startDate, endDate, description, sourceText)
