package com.microsoft.graphrag.index

import com.fasterxml.jackson.annotation.JsonProperty
import nl.cwts.networkanalysis.LeidenAlgorithm
import nl.cwts.networkanalysis.Network
import nl.cwts.util.LargeDoubleArray
import nl.cwts.util.LargeIntArray
import java.util.Random

/** Settings shared with Python's cluster_graph section. */
data class ClusteringConfig(
    @param:JsonProperty("max_cluster_size") val maxClusterSize: Int = 10,
    @param:JsonProperty("use_lcc") val useLargestComponent: Boolean = true,
    val seed: Long? = 0xDEADBEEF,
) {
    init {
        require(maxClusterSize > 0) { "cluster_graph.max_cluster_size must be positive." }
    }
}

/** Build a hierarchy by reclustering oversized Leiden communities on their induced graphs. */
class CommunityDetectionWorkflow(
    private val config: ClusteringConfig = ClusteringConfig(),
) {
    fun detect(
        entities: List<Entity>,
        relationships: List<Relationship>,
    ): CommunityDetectionResult {
        val ids = entities.mapTo(hashSetOf()) { it.id }
        val unique =
            relationships
                .filter { it.sourceId in ids && it.targetId in ids }
                .associateBy { minOf(it.sourceId, it.targetId) to maxOf(it.sourceId, it.targetId) }
        val edges =
            unique.entries
                .sortedWith(compareBy({ it.key.first }, { it.key.second }))
                .map { (pair, relationship) -> WeightedEdge(pair.first, pair.second, relationship.weight ?: 1.0) }
        val components = components(edges)
        val activeEdges =
            if (config.useLargestComponent) {
                val largest = components.maxByOrNull { it.size }.orEmpty()
                edges.filter { it.source in largest && it.target in largest }
            } else {
                edges
            }
        val random = config.seed?.let(::Random) ?: Random()
        val assignments = mutableListOf<CommunityAssignment>()
        val parents = linkedMapOf<Int, Int>()
        val pending = ArrayDeque<Pair<List<WeightedEdge>, Int?>>()
        pending.add(activeEdges to null)
        var nextId = 0
        while (pending.isNotEmpty()) {
            val (current, parent) = pending.removeFirst()
            val nodes = current.flatMap { listOf(it.source, it.target) }.distinct().sorted()
            if (nodes.isEmpty()) continue
            val groups = partition(nodes, current, random)
            if (parent != null && groups.size == 1) continue
            val communityByNode = mutableMapOf<String, Int>()
            val oversized = hashSetOf<Int>()
            for (group in groups) {
                val id = nextId++
                if (parent != null) parents[id] = parent
                if (group.size > config.maxClusterSize) oversized.add(id)
                group.forEach { node ->
                    communityByNode[node] = id
                    assignments.add(CommunityAssignment(node, id))
                }
            }
            current
                .filter { edge ->
                    val group = communityByNode.getValue(edge.source)
                    group in oversized && group == communityByNode[edge.target]
                }.groupBy { communityByNode.getValue(it.source) }
                .forEach { (group, groupEdges) -> pending.add(groupEdges to group) }
        }
        return CommunityDetectionResult(assignments, parents)
    }

    private fun partition(
        nodes: List<String>,
        edges: List<WeightedEdge>,
        random: Random,
    ): List<List<String>> {
        val usable = edges.filter { it.source != it.target && it.weight.isFinite() && it.weight > 0 }
        if (usable.isEmpty()) return components(edges).map { it.sorted() }
        val nodeIndex = nodes.withIndex().associate { it.value to it.index }
        val endpoints = Array(2) { LargeIntArray(usable.size.toLong()) }
        val weights = LargeDoubleArray(usable.size.toLong())
        usable.forEachIndexed { index, edge ->
            val offset = index.toLong()
            endpoints[0].set(offset, nodeIndex.getValue(edge.source))
            endpoints[1].set(offset, nodeIndex.getValue(edge.target))
            weights.set(offset, edge.weight)
        }
        val network = Network(nodes.size, true, endpoints, weights, false, true)
        val resolution = 1.0 / (2.0 * network.totalEdgeWeight)
        val clusters = LeidenAlgorithm(resolution, 1, 0.001, random).findClustering(network)
        return nodes.groupBy { clusters.getCluster(nodeIndex.getValue(it)) }.values.sortedBy { it.first() }
    }

    private fun components(edges: List<WeightedEdge>): List<Set<String>> {
        val adjacency = sortedMapOf<String, MutableSet<String>>()
        edges.forEach { edge ->
            adjacency.getOrPut(edge.source) { linkedSetOf() }.add(edge.target)
            adjacency.getOrPut(edge.target) { linkedSetOf() }.add(edge.source)
        }
        val visited = hashSetOf<String>()
        val result = mutableListOf<Set<String>>()
        for (node in adjacency.keys) {
            if (!visited.add(node)) continue
            val members = linkedSetOf(node)
            val queue = ArrayDeque(listOf(node))
            while (queue.isNotEmpty()) {
                adjacency.getValue(queue.removeFirst()).filter(visited::add).forEach {
                    members.add(it)
                    queue.add(it)
                }
            }
            result.add(members)
        }
        return result
    }

    private data class WeightedEdge(
        val source: String,
        val target: String,
        val weight: Double,
    )
}
