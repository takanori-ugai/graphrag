package com.microsoft.graphrag.index

import com.fasterxml.jackson.annotation.JsonProperty
import java.util.Locale
import kotlin.math.log2

/** Configuration of the JVM English noun-phrase extractor and its co-occurrence graph. */
data class FastGraphConfig(
    @param:JsonProperty("normalize_edge_weights") val normalizeWeights: Boolean = true,
    @param:JsonProperty("text_analyzer") val analyzer: FastTextAnalyzer = FastTextAnalyzer(),
)

data class FastTextAnalyzer(
    @param:JsonProperty("extractor_type") val type: String = "regex_english",
    @param:JsonProperty("max_word_length") val maxWordLength: Int = 15,
    @param:JsonProperty("word_delimiter") val delimiter: String = " ",
    @param:JsonProperty("exclude_nouns") val excludeNouns: List<String>? = null,
)

internal class FastGraphExtraction(
    private val analyzer: FastTextAnalyzer,
) {
    init {
        require(analyzer.type == "regex_english") { "Unsupported Kotlin fast-index extractor: ${analyzer.type}" }
        require(analyzer.maxWordLength > 0 && analyzer.delimiter.isNotEmpty()) { "Invalid fast-index text analyzer settings." }
    }

    private val excluded = (analyzer.excludeNouns ?: STOP_WORDS).mapTo(hashSetOf()) { it.lowercase(Locale.ROOT) }

    fun extract(textUnits: List<TextUnit>): GraphExtractResult {
        val entitySources = linkedMapOf<String, MutableSet<String>>()
        val edgeSources = linkedMapOf<Pair<String, String>, MutableSet<String>>()
        for (unit in textUnits) {
            val titles = phrases(unit.text).sorted()
            titles.forEach { entitySources.getOrPut(it) { linkedSetOf() }.add(unit.id) }
            for (left in titles.indices) {
                for (right in left + 1 until titles.size) {
                    edgeSources.getOrPut(titles[left] to titles[right]) { linkedSetOf() }.add(unit.id)
                }
            }
        }
        require(textUnits.isEmpty() || entitySources.isNotEmpty()) { "Fast graph extraction found no English noun phrases." }
        val chunksByUnit = textUnits.associate { it.id to it.chunkId }

        fun chunks(ids: Set<String>) = ids.joinToString(", ") { chunksByUnit.getValue(it) }
        return GraphExtractResult(
            entities =
                entitySources.map { (title, ids) ->
                    Entity(title, title, "NOUN PHRASE", chunks(ids), textUnitIds = ids.toList(), rank = ids.size.toDouble())
                },
            relationships =
                edgeSources.map { (edge, ids) ->
                    Relationship(
                        sourceId = edge.first,
                        targetId = edge.second,
                        type = "CO_OCCURRENCE",
                        sourceChunkId = chunks(ids),
                        weight = ids.size.toDouble(),
                        textUnitIds = ids.toList(),
                    )
                },
        )
    }

    private fun phrases(text: String): Set<String> =
        buildSet {
            WORD_RUN.findAll(text).forEach { run ->
                val phrase = ArrayList<String>()

                fun flush() {
                    if (phrase.size > 1 || phrase.any { it.first().isUpperCase() || '-' in it }) {
                        add(phrase.joinToString(analyzer.delimiter).uppercase(Locale.ROOT))
                    }
                    phrase.clear()
                }
                WORD.findAll(run.value).forEach { match ->
                    val word = match.value
                    val normalized = word.lowercase(Locale.ROOT)
                    if (word.length > analyzer.maxWordLength || normalized in excluded || normalized in VERBS) {
                        flush()
                    } else {
                        phrase.add(word)
                        if (phrase.size == MAX_PHRASE_WORDS) flush()
                    }
                }
                flush()
            }
        }

    private companion object {
        const val MAX_PHRASE_WORDS = 4
        val WORD = Regex("[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*")
        val WORD_RUN = Regex("${WORD.pattern}(?:[ \t]+${WORD.pattern})*")
        val STOP_WORDS =
            (
                "a an the and or but of for in on to at by with as from into onto about after before during through over under " +
                    "this that these those he she it they i you we them their our its is are was were be been being have has had " +
                    "do does did can could may might must will would shall should not no if then there here between while where " +
                    "when which what who how so such than very more most each any all some other both only also"
            ).split(' ')
        val VERBS =
            (
                "use uses used include includes included make makes made build builds built create creates created " +
                    "develop develops developed analyze analyzes analyzed support supports supported contain contains " +
                    "provide provides provided meet meets met connect connects connected detect detects detected"
            ).split(' ').toSet()
    }
}

internal fun normalizeCoOccurrenceWeights(
    entities: List<Entity>,
    relationships: List<Relationship>,
): List<Relationship> {
    val frequencies = entities.associate { it.id to it.textUnitIds.size.toDouble() }
    val totalNodes = frequencies.values.sum()
    val totalEdges = relationships.sumOf { it.textUnitIds.size }
    return relationships.map { edge ->
        val probability = edge.textUnitIds.size.toDouble() / totalEdges
        val source = frequencies.getValue(edge.sourceId) / totalNodes
        val target = frequencies.getValue(edge.targetId) / totalNodes
        edge.copy(weight = probability * log2(probability / (source * target)))
    }
}
