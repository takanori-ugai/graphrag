package com.microsoft.graphrag.index

import com.fasterxml.jackson.annotation.JsonProperty
import kotlin.math.floor
import kotlin.math.sqrt

/** Optional graph pruning using Python's frequency, degree and weight controls. */
data class FastGraphPruning(
    @param:JsonProperty("min_node_freq") val minFrequency: Int = 2,
    @param:JsonProperty("max_node_freq_std") val maxFrequencyStd: Double? = null,
    @param:JsonProperty("min_node_degree") val minDegree: Int = 1,
    @param:JsonProperty("max_node_degree_std") val maxDegreeStd: Double? = null,
    @param:JsonProperty("min_edge_weight_pct") val minEdgePercentile: Double = 40.0,
    @param:JsonProperty("remove_ego_nodes") val removeEgoNode: Boolean = true,
    @param:JsonProperty("lcc_only") val largestComponentOnly: Boolean = false,
) {
    init {
        require(minFrequency >= 0 && minDegree >= 0 && minEdgePercentile in 0.0..100.0) {
            "Invalid fast graph pruning thresholds."
        }
    }

    internal fun apply(graph: GraphExtractResult): GraphExtractResult {
        val neighbors = adjacency(graph.relationships)
        val degrees = graph.entities.associate { it.id to (neighbors[it.id]?.size ?: 0) }
        val ego = if (removeEgoNode) degrees.maxByOrNull { it.value }?.key else null
        val degreeLimit = upperThreshold(degrees.values.toList(), maxDegreeStd)
        val candidates =
            graph.entities.filter { entity ->
                val degree = degrees.getValue(entity.id)
                entity.id != ego && degree >= minDegree && degree <= degreeLimit && entity.textUnitIds.size >= minFrequency
            }
        val frequencyLimit = upperThreshold(candidates.map { it.textUnitIds.size }, maxFrequencyStd)
        val kept = candidates.filter { it.textUnitIds.size <= frequencyLimit }
        val ids = kept.mapTo(hashSetOf()) { it.id }
        val connected = graph.relationships.filter { it.sourceId in ids && it.targetId in ids }
        val minimum =
            if (connected.isEmpty() || minEdgePercentile == 0.0) {
                Double.NEGATIVE_INFINITY
            } else {
                val weights = connected.map { it.weight ?: 1.0 }.sorted()
                val index = weights.lastIndex * minEdgePercentile / 100
                val lower = floor(index).toInt()
                val upper = minOf(lower + 1, weights.lastIndex)
                weights[lower] + (index - lower) * (weights[upper] - weights[lower])
            }
        val edges = connected.filter { (it.weight ?: 1.0) >= minimum }
        val largest = if (largestComponentOnly && edges.isNotEmpty()) largestComponent(adjacency(edges)) else ids
        val result = GraphExtractResult(kept.filter { it.id in largest }, edges.filter { it.sourceId in largest && it.targetId in largest })
        require(result.entities.isNotEmpty() && result.relationships.isNotEmpty()) {
            "Fast graph pruning removed every entity or relationship. Adjust prune_graph thresholds."
        }
        return result
    }

    private fun upperThreshold(
        values: List<Int>,
        deviation: Double?,
    ): Double {
        if (values.isEmpty() || deviation == null) return Double.POSITIVE_INFINITY
        val mean = values.average()
        return mean + deviation * sqrt(values.sumOf { (it - mean) * (it - mean) } / values.size)
    }

    private fun adjacency(edges: List<Relationship>): Map<String, Set<String>> {
        val neighbors = linkedMapOf<String, MutableSet<String>>()
        edges.forEach { edge ->
            neighbors.getOrPut(edge.sourceId) { linkedSetOf() }.add(edge.targetId)
            neighbors.getOrPut(edge.targetId) { linkedSetOf() }.add(edge.sourceId)
        }
        return neighbors
    }

    private fun largestComponent(neighbors: Map<String, Set<String>>): Set<String> {
        val visited = hashSetOf<String>()
        var largest = emptySet<String>()
        for (root in neighbors.keys) {
            if (!visited.add(root)) continue
            val component = linkedSetOf(root)
            val queue = ArrayDeque(listOf(root))
            while (queue.isNotEmpty()) {
                for (neighbor in neighbors.getValue(queue.removeFirst())) {
                    if (visited.add(neighbor)) {
                        component.add(neighbor)
                        queue.add(neighbor)
                    }
                }
            }
            if (component.size > largest.size) largest = component
        }
        return largest
    }
}
