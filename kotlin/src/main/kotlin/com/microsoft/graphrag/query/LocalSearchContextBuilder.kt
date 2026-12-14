package com.microsoft.graphrag.query

import com.knuddels.jtokkit.Encodings
import com.knuddels.jtokkit.api.Encoding
import com.knuddels.jtokkit.api.EncodingType
import com.microsoft.graphrag.index.Claim
import com.microsoft.graphrag.index.CommunityAssignment
import com.microsoft.graphrag.index.CommunityReport
import com.microsoft.graphrag.index.Covariate
import com.microsoft.graphrag.index.Entity
import com.microsoft.graphrag.index.EntitySummary
import com.microsoft.graphrag.index.Relationship
import com.microsoft.graphrag.index.TextEmbedding
import com.microsoft.graphrag.index.TextUnit
import com.microsoft.graphrag.index.VectorSearch
import com.microsoft.graphrag.index.covariateId
import dev.langchain4j.model.embedding.EmbeddingModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Builds local-search context similar to the Python LocalSearchMixedContext: maps queries to entities,
 * assembles entities/relationships/claims/communities/text-unit tables under a token budget, and
 * optionally adds conversation history.
 */
@Suppress("LongParameterList", "TooManyFunctions", "LargeClass")
class LocalSearchContextBuilder(
    private val embeddingModel: EmbeddingModel,
    private val vectorStore: VectorSearch,
    private val textUnits: List<TextUnit>,
    private val textEmbeddings: List<TextEmbedding>,
    private val entities: List<Entity>,
    private val entitySummaries: List<EntitySummary>,
    private val relationships: List<Relationship>,
    private val claims: List<Claim>,
    private val covariates: Map<String, List<Covariate>>,
    private val communities: List<CommunityAssignment>,
    private val communityReports: List<CommunityReport>,
    private val columnDelimiter: String = "|",
) {
    private val entityNames = entities.associate { it.id to it.name }

    /**
     * Single conversation turn used for building conversational context.
     *
     * @property role Role of the speaker.
     * @property content Turn content.
     */
    data class ConversationTurn(
        val role: Role,
        val content: String,
    ) {
        /**
         * Role of a conversation participant.
         */
        enum class Role {
            USER,
            ASSISTANT,
            SYSTEM,
        }
    }

    /**
     * Conversation history container.
     *
     * @property turns Ordered list of conversation turns.
     */
    data class ConversationHistory(
        val turns: List<ConversationTurn>,
    ) {
        /**
         * Extracts up to the most recent user messages from the conversation.
         *
         * @param maxTurns The maximum number of user turns to include; if more user turns exist only the most
         * recent `maxTurns` are returned.
         * @return A list of user turn contents in reverse chronological order. If fewer than `maxTurns` user turns exist, returns all user turns.
         */
        fun getUserTurns(maxTurns: Int): List<String> =
            turns
                .filter { it.role == ConversationTurn.Role.USER }
                .asReversed()
                .let { if (maxTurns > 0) it.take(maxTurns) else it }
                .map { it.content }
    }

    /**
     * Result of building a local search context.
     *
     * @property contextText Rendered context text.
     * @property contextChunks Selected context chunks with scores.
     * @property contextRecords Structured context records keyed by section.
     * @property llmCalls LLM call count attributed to context building.
     * @property promptTokens Prompt token count for context building.
     * @property outputTokens Output token count for context building.
     * @property llmCallsCategories LLM call counts grouped by category.
     * @property promptTokensCategories Prompt token counts grouped by category.
     * @property outputTokensCategories Output token counts grouped by category.
     */
    data class LocalContextResult(
        val contextText: String,
        val contextChunks: List<QueryContextChunk>,
        val contextRecords: Map<String, List<MutableMap<String, String>>>,
        val llmCalls: Int = 0,
        val promptTokens: Int = 0,
        val outputTokens: Int = 0,
        val llmCallsCategories: Map<String, Int> = emptyMap(),
        val promptTokensCategories: Map<String, Int> = emptyMap(),
        val outputTokensCategories: Map<String, Int> = emptyMap(),
    )

    /**
     * Builds a local search context for a query by assembling prioritized sections (conversation history,
     * communities, entities, relationships, claims, covariates, and text sources) within a token budget.
     *
     * The builder maps the query to entities (optionally including recent conversation turns), allocates tokens
     * across community, local, and text-source sections according to proportions, and returns the assembled
     * context text, context chunks, and per-section context records and token metrics.
     *
     * @param query The user's query used to find relevant entities and text.
     * @param conversationHistory Optional conversation history to include; used when enriching the query and
     * optionally added as a context section.
     * @param includeEntityNames Exact entity names to force-include in the mapped entity set (case-insensitive).
     * @param excludeEntityNames Exact entity names to exclude from the mapped entity set (case-insensitive).
     * @param conversationHistoryMaxTurns Maximum number of recent turns to consider from conversation history.
     * @param conversationHistoryUserTurnsOnly If true, only user turns (and associated assistant answers when
     * formatting) are considered when extracting history.
     * @param conversationHistoryRecencyBias If true, prefers more recent turns when enforcing the max-turn limit.
     * @param maxContextTokens Total token budget available for the assembled context.
     * @param textUnitProp Fraction of maxContextTokens reserved for source/text-unit content (0.0-1.0).
     * @param communityProp Fraction of maxContextTokens reserved for community content (0.0-1.0). Must satisfy
     * communityProp + textUnitProp <= 1.0.
     * @param topKMappedEntities Max number of entities to retrieve for local context mapping.
     * @param topKRelationships Max number of relationships to include per selected entities (used as a
     * per-entity budget multiplier in some filters).
     * @param topKClaims Max number of claims to include.
     * @param topKCommunities Max number of communities to include.
     * @param includeCommunityRank If true, includes community rank values in the community section output.
     * @param includeEntityRank If true, includes entity rank values in the entity section output.
     * @param includeRelationshipWeight If true, includes relationship weight values in the relationship section output.
     * @param relationshipRankingAttribute Attribute name used to rank relationships (e.g., "rank", "weight", or
     * a numeric attribute key).
     * @param useCommunitySummary If true, uses the community summary text when building community sections.
     * @param minCommunityRank Minimum community rank threshold for including a community report.
     * @param returnCandidateContext If true, populates contextRecords with candidate items for sections even
     * when not all candidates fit into the final context; marks which candidates were included via the
     * `in_context` flag.
     * @param contextCallbacks Optional callbacks invoked with the final LocalContextResult before it is returned.
     *
     * @return A LocalContextResult containing the assembled context text, selected context chunks,
     * contextRecords broken down by section, and token/LLM metrics for the build operation.
     */
    @Suppress("LongMethod", "ReturnCount", "LongParameterList", "CyclomaticComplexMethod", "NestedBlockDepth")
    suspend fun buildContext(
        query: String,
        conversationHistory: ConversationHistory? = null,
        includeEntityNames: List<String> = emptyList(),
        excludeEntityNames: List<String> = emptyList(),
        conversationHistoryMaxTurns: Int = 5,
        conversationHistoryUserTurnsOnly: Boolean = true,
        conversationHistoryRecencyBias: Boolean = false,
        maxContextTokens: Int = 8000,
        textUnitProp: Double = 0.5,
        communityProp: Double = 0.25,
        topKMappedEntities: Int = 10,
        topKRelationships: Int = 10,
        topKClaims: Int = 10,
        topKCommunities: Int = Int.MAX_VALUE,
        includeCommunityRank: Boolean = false,
        includeEntityRank: Boolean = false,
        includeRelationshipWeight: Boolean = false,
        relationshipRankingAttribute: String = "rank",
        useCommunitySummary: Boolean = false,
        minCommunityRank: Int = 0,
        returnCandidateContext: Boolean = false,
        contextCallbacks: List<(LocalContextResult) -> Unit> = emptyList(),
    ): LocalContextResult {
        require(
            communityProp >= 0 && textUnitProp >= 0 && communityProp + textUnitProp <= 1.0,
        ) { "community_prop + text_unit_prop must be <= 1" }

        val queryForEntities =
            if (conversationHistory != null) {
                val priorQuestions = conversationHistory.getUserTurns(conversationHistoryMaxTurns).joinToString("\n")
                "$query\n$priorQuestions"
            } else {
                query
            }

        val selectedEntities =
            mapQueryToEntities(
                queryForEntities,
                includeEntityNames,
                excludeEntityNames,
                topKMappedEntities,
                oversample = 2,
            )

        val sections = mutableListOf<String>()
        val usedChunks = mutableListOf<QueryContextChunk>()
        val contextRecords = mutableMapOf<String, MutableList<MutableMap<String, String>>>()
        var remainingTokens = maxContextTokens
        // Reserve the separators as sections are committed so the rendered context stays in budget.
        val separatorTokens = tokenCount("\n\n")

        fun available() = (remainingTokens - if (sections.isEmpty()) 0 else separatorTokens).coerceAtLeast(0)

        fun commit(text: String) {
            if (text.isBlank()) return
            remainingTokens -= tokenCount(text) + if (sections.isEmpty()) 0 else separatorTokens
            sections += text
        }

        // conversation history context
        if (conversationHistory != null && conversationHistory.turns.isNotEmpty()) {
            val (historySection, historyRecords) =
                buildConversationHistorySection(
                    conversationHistory = conversationHistory,
                    includeUserOnly = conversationHistoryUserTurnsOnly,
                    maxQaTurns = conversationHistoryMaxTurns,
                    recencyBias = conversationHistoryRecencyBias,
                    tokenBudget = available(),
                    columnDelimiter = columnDelimiter,
                    tokenCount = ::tokenCount,
                )
            commit(historySection)
            if (historyRecords.isNotEmpty()) contextRecords["conversation history"] = historyRecords.toMutableList()
        }

        // community context
        val distributable = remainingTokens
        val communityTokens = minOf(available(), (distributable * communityProp).toInt())
        val (communitySection, _) =
            buildCommunitySection(
                selectedEntities,
                tokenBudget = communityTokens,
                useCommunitySummary = useCommunitySummary,
                includeRank = includeCommunityRank,
                minCommunityRank = minCommunityRank,
                topK = topKCommunities,
                returnCandidateContext = returnCandidateContext,
                contextRecords = contextRecords,
            )
        commit(communitySection)

        val localProp = (1.0 - communityProp - textUnitProp).coerceAtLeast(0.0)
        val localTokens = minOf(available(), (distributable * localProp).toInt())
        val (entitySection, _) =
            buildEntitySection(
                selectedEntities = selectedEntities,
                includeEntityRank = includeEntityRank,
                tokenBudget = localTokens,
                returnCandidateContext = returnCandidateContext,
                contextRecords = contextRecords,
            )
        val trial = { candidates: List<Entity>, includeCandidates: Boolean ->
            buildAssociatedSections(
                candidates,
                entitySection,
                localTokens,
                includeRelationshipWeight,
                relationshipRankingAttribute,
                topKRelationships,
                topKClaims,
                includeCandidates,
            )
        }
        var accepted = AssociatedSections(emptyList(), emptyMap())
        for (size in 1..selectedEntities.size) {
            val proposed = trial(selectedEntities.take(size), false)
            val text = (listOf(entitySection) + proposed.sections).filter(String::isNotBlank).joinToString("\n\n")
            if (tokenCount(text) > localTokens) break
            accepted = proposed
        }
        commit((listOf(entitySection) + accepted.sections).filter(String::isNotBlank).joinToString("\n\n"))
        if (returnCandidateContext) {
            for ((key, candidates) in trial(selectedEntities, true).records) {
                val included = accepted.records[key].orEmpty().mapTo(hashSetOf(), ::recordIdentity)
                contextRecords[key] =
                    candidates
                        .map { it.toMutableMap().apply { this["in_context"] = (recordIdentity(this) in included).toString() } }
                        .toMutableList()
            }
        } else {
            contextRecords.putAll(accepted.records)
        }

        val textUnitTokens = minOf(available(), (distributable * textUnitProp).toInt())
        val sourceResult = buildSourceSection(selectedEntities, textUnitTokens, returnCandidateContext, contextRecords)
        if (sourceResult.section.isNotBlank()) {
            commit(sourceResult.section)
            usedChunks += sourceResult.chunks
        }

        val contextText = sections.joinToString(separator = "\n\n")
        val includedIds = contextRecords["entities"].orEmpty().filter { it["in_context"] != "false" }.mapTo(hashSetOf()) { it["id"] }
        val finalChunks =
            usedChunks.ifEmpty {
                selectedEntities.filter { (it.shortId ?: it.id) in includedIds }.map(::entityChunk)
            }
        val promptTokens = tokenCount(contextText)
        val result =
            LocalContextResult(
                contextText = contextText,
                contextChunks = finalChunks,
                contextRecords = contextRecords,
                llmCalls = 0,
                promptTokens = promptTokens,
                outputTokens = 0,
                llmCallsCategories = mapOf("build_context" to 0),
                promptTokensCategories = mapOf("build_context" to promptTokens),
                outputTokensCategories = mapOf("build_context" to 0),
            )
        contextCallbacks.forEach { it(result) }
        return result
    }

    private data class AssociatedSections(
        val sections: List<String>,
        val records: Map<String, MutableList<MutableMap<String, String>>>,
    )

    private fun recordIdentity(record: Map<String, String>): Any =
        record["id"]?.takeIf(String::isNotBlank) ?: record.filterKeys { it != "in_context" }

    private fun buildAssociatedSections(
        entities: List<Entity>,
        entitySection: String,
        budget: Int,
        includeWeight: Boolean,
        ranking: String,
        topKRelationships: Int,
        topKClaims: Int,
        includeCandidates: Boolean,
    ): AssociatedSections {
        val records = mutableMapOf<String, MutableList<MutableMap<String, String>>>()
        val identifiers = entities.flatMap { listOf(it.id, it.name) }.toSet()
        val sections = mutableListOf<String>()

        fun remaining(): Int {
            val prefix = (listOf(entitySection) + sections).filter(String::isNotBlank).joinToString("\n\n")
            return budget - if (prefix.isEmpty()) 0 else tokenCount("$prefix\n\n")
        }
        sections +=
            buildRelationshipSection(
                entities,
                includeWeight,
                ranking,
                topKRelationships,
                remaining(),
                includeCandidates,
                records,
                identifiers,
            ).first
        for ((type, values) in covariates) {
            sections += buildCovariateSection(type, values, entities, remaining(), includeCandidates, records).first
        }
        sections += buildClaimSection(entities, remaining(), topKClaims, records, includeCandidates, identifiers).first
        return AssociatedSections(sections, records)
    }

    /**
     * Finds entities relevant to `query` by embedding the query and nearest-neighbor lookup,
     * while forcing inclusion and exclusion by name.
     *
     * The function obtains an embedding for `query` and retrieves `k * oversample` nearest entities
     * from the local vector store, then merges those neighbors with any entities whose names match
     * `includeEntityNames`. Name matching for both include and exclude lists is case-insensitive.
     * Explicitly included entities come first. Automatic matches are filtered by the exclude list and de-duplicated.
     *
     * @param query The text query to map to entities.
     * @param includeEntityNames Entity names that should always be considered for inclusion (case-insensitive).
     * @param excludeEntityNames Entity names to exclude from the final results (case-insensitive).
     * @param k The base nearest-neighbor count, or maximum rank-based matches for an empty query.
     * @param oversample The multiplier used to fetch extra nearest neighbors.
     * @return The ordered list of explicitly included and automatically matched entities.
     */
    private suspend fun mapQueryToEntities(
        query: String,
        includeEntityNames: List<String>,
        excludeEntityNames: List<String>,
        k: Int,
        oversample: Int,
    ): List<Entity> {
        val excludeSet = excludeEntityNames.map { it.lowercase() }.toSet()
        val entityById = entities.associateBy { it.id }
        val entityByName = entities.groupBy { it.name.lowercase() }
        val nearest =
            if (query.isEmpty()) {
                entities.sortedByDescending { it.rank?.takeIf(Double::isFinite) ?: 0.0 }.take(k)
            } else {
                val seed = embed(query)
                seed
                    ?.let { vector -> withContext(Dispatchers.IO) { vectorStore.nearestEntities(vector, k * oversample) } }
                    .orEmpty()
                    .mapNotNull { (entityId, _) -> entityById[entityId] }
            }
        val included = includeEntityNames.flatMap { entityByName[it.lowercase()].orEmpty() }.distinctBy { it.id }
        val includedIds = included.mapTo(hashSetOf()) { it.id }
        val matched = nearest.filterNot { it.name.lowercase() in excludeSet || it.id in includedIds }.distinctBy { it.id }
        return included + matched.take(k)
    }

    /**
     * Builds the "Entities" section text and reports the number of tokens it consumes.
     *
     * Builds a delimited table of selected entities (id, name, description, optional rank and attributes),
     * appending rows until the provided token budget is reached. Populates `contextRecords["entities"]`
     * with included rows; if `returnCandidateContext` is true, populates that key with candidate records
     * for all considered entities with an `"in_context"` flag indicating inclusion.
     *
     * @param selectedEntities Entities to consider for inclusion in the section.
     * @param includeEntityRank If true, include a `rank` column in the header and rows.
     * @param tokenBudget Maximum number of tokens allowed for this section; rows that would exceed the
     *   budget are omitted.
     * @param returnCandidateContext If true, write candidate records for all considered entities with
     *   `"in_context"` set to `"true"` for included rows and `"false"` otherwise.
     * @param contextRecords Mutable map that will receive the section's record list under the `"entities"` key.
     * @return A Pair whose first element is the section text (empty string if no rows were added) and whose
     *   second element is the number of tokens consumed by the returned section.
     */
    @Suppress("CyclomaticComplexMethod")
    private fun buildEntitySection(
        selectedEntities: List<Entity>,
        includeEntityRank: Boolean,
        tokenBudget: Int,
        returnCandidateContext: Boolean,
        contextRecords: MutableMap<String, MutableList<MutableMap<String, String>>>,
    ): Pair<String, Int> {
        if (selectedEntities.isEmpty()) return "" to 0
        val summariesById = entitySummaries.associateBy { it.entityId }
        val attributeKeys =
            selectedEntities
                .firstOrNull()
                ?.attributes
                ?.keys
                ?.toList() ?: emptyList()
        val headerParts = mutableListOf("id", "entity", "description")
        if (includeEntityRank) headerParts += "number of relationships"
        headerParts.addAll(attributeKeys)
        val header = headerParts.joinToString(columnDelimiter)
        val builder = StringBuilder("-----Entities-----\n$header\n")
        var tokens = tokenCount(builder.toString())
        val includedIds = mutableSetOf<String>()
        val records = mutableListOf<MutableMap<String, String>>()

        for (entity in selectedEntities) {
            val description = summariesById[entity.id]?.summary ?: entity.description.orEmpty()
            val cells = mutableListOf(entity.shortId ?: entity.id, entity.name, description)
            if (includeEntityRank) cells += entityRank(entity)
            attributeKeys.forEach { key -> cells += (entity.attributes[key] ?: "") }
            val row = cells.joinToString(columnDelimiter) { escapeContextCell(it, columnDelimiter) } + "\n"
            val rowTokens = tokenCount(row)
            if (tokenCount(builder.toString() + row) > tokenBudget) break
            builder.append(row)
            tokens += rowTokens
            includedIds += entity.id
            records +=
                headerParts
                    .zip(cells)
                    .toMap()
                    .toMutableMap()
                    .apply { this["in_context"] = "true" }
        }
        val text = if (records.isEmpty()) "" else builder.toString().trimEnd()
        if (records.isNotEmpty()) contextRecords["entities"] = records.toMutableList()

        if (returnCandidateContext) {
            val candidateRecords =
                selectedEntities.map { entity ->
                    val description = summariesById[entity.id]?.summary ?: entity.description.orEmpty()
                    val cells = mutableListOf(entity.shortId ?: entity.id, entity.name, description)
                    if (includeEntityRank) cells += entityRank(entity)
                    attributeKeys.forEach { key -> cells += (entity.attributes[key] ?: "") }
                    val record = headerParts.zip(cells).toMap().toMutableMap()
                    record["in_context"] = if (entity.id in includedIds) "true" else "false"
                    record
                }
            contextRecords["entities"] = candidateRecords.toMutableList()
        }
        return if (text.isBlank()) "" to 0 else text to tokens
    }

    /**
     * Builds a formatted "Relationships" section constrained by a token budget and returns the section text and
     * tokens used.
     *
     * Populates contextRecords["relationships"] with either the included relationship rows (marked `in_context = true`)
     * or candidate relationship records (marked `in_context = false` or true depending on inclusion) when
     * `returnCandidateContext`
     * is set. Respects `tokenBudget` and may return an empty section if no relationships fit or none are available.
     *
     * @param selectedEntities Entities considered as the focal set for relationship selection.
     * @param includeRelationshipWeight If true, include the relationship `weight` column in the output and records.
     * @param relationshipRankingAttribute Attribute name used to rank relationships when selecting candidates.
     * @param topK Maximum number of relationships to consider per selected entity for the filtered selection.
     * @param tokenBudget Maximum allowed tokens for the built section; the function will stop adding rows when
     * exceeded.
     * @param returnCandidateContext When true, populate `contextRecords["relationships"]` with candidate
     * records and mark which are in-context.
     * @param contextRecords Mutable map that will be updated with relationship records under the
     * "relationships" key when applicable.
     * @param selectedIdentifiers Set of entity identifiers used to determine which relationships are relevant.
     *
     * @return A Pair whose first element is the formatted relationships section (empty string if none) and
     * whose second element is the token count used.
     */
    @Suppress("CyclomaticComplexMethod", "ReturnCount", "LongMethod")
    private fun buildRelationshipSection(
        selectedEntities: List<Entity>,
        includeRelationshipWeight: Boolean,
        relationshipRankingAttribute: String,
        topK: Int,
        tokenBudget: Int,
        returnCandidateContext: Boolean,
        contextRecords: MutableMap<String, MutableList<MutableMap<String, String>>>,
        selectedIdentifiers: Set<String>,
    ): Pair<String, Int> {
        if (selectedEntities.isEmpty() || relationships.isEmpty()) {
            if (returnCandidateContext) {
                val candidates = sortedRelationshipsForCandidates(selectedEntities, relationshipRankingAttribute)
                val headers = relationshipHeaders()
                if (includeRelationshipWeight) headers += "weight"
                val attributeKeys =
                    candidates
                        .firstOrNull()
                        ?.attributes
                        ?.keys
                        ?.filterNot { key -> headers.contains(key) || key.equals("weight", ignoreCase = true) }
                        ?: emptyList()
                headers.addAll(attributeKeys)
                val candidateRecords =
                    candidates.map { rel ->
                        buildRelationshipRecord(
                            rel = rel,
                            headers = headers,
                            includeWeight = includeRelationshipWeight,
                            attributeKeys = attributeKeys,
                            inContext = false,
                        )
                    }
                contextRecords["relationships"] = candidateRecords.toMutableList()
            }
            return "" to 0
        }
        val filtered = filterRelationships(selectedIdentifiers, topK * selectedEntities.size, relationshipRankingAttribute)
        if (filtered.isEmpty()) {
            if (returnCandidateContext) {
                val candidates = sortedRelationshipsForCandidates(selectedEntities, relationshipRankingAttribute)
                val headers = relationshipHeaders()
                if (includeRelationshipWeight) headers += "weight"
                val attributeKeys =
                    candidates
                        .firstOrNull()
                        ?.attributes
                        ?.keys
                        ?.filterNot { key -> headers.contains(key) || key.equals("weight", ignoreCase = true) }
                        ?: emptyList()
                headers.addAll(attributeKeys)
                val candidateRecords =
                    candidates.map { rel ->
                        buildRelationshipRecord(
                            rel = rel,
                            headers = headers,
                            includeWeight = includeRelationshipWeight,
                            attributeKeys = attributeKeys,
                            inContext = false,
                        )
                    }
                contextRecords["relationships"] = candidateRecords.toMutableList()
            }
            return "" to 0
        }

        val headers = relationshipHeaders()
        if (includeRelationshipWeight) headers += "weight"
        val attributeKeys =
            filtered
                .firstOrNull()
                ?.attributes
                ?.keys
                ?.filterNot { key -> headers.contains(key) || key.equals("weight", ignoreCase = true) }
                ?: emptyList()
        headers.addAll(attributeKeys)
        val header = headers.joinToString(columnDelimiter)
        val builder = StringBuilder("-----Relationships-----\n$header\n")
        var tokens = tokenCount(builder.toString())
        val includedIds = mutableSetOf<String>()
        val records = mutableListOf<MutableMap<String, String>>()
        val candidateRelationships =
            if (returnCandidateContext) {
                sortedRelationshipsForCandidates(
                    selectedEntities = selectedEntities,
                    rankingAttribute = relationshipRankingAttribute,
                )
            } else {
                emptyList()
            }
        if (tokenBudget <= tokens) {
            if (returnCandidateContext) {
                val candidateRecords =
                    candidateRelationships.map { rel ->
                        buildRelationshipRecord(
                            rel = rel,
                            headers = headers,
                            includeWeight = includeRelationshipWeight,
                            attributeKeys = attributeKeys,
                            inContext = false,
                        )
                    }
                contextRecords["relationships"] = candidateRecords.toMutableList()
            }
            return "" to 0
        }

        for (rel in filtered) {
            val rowParts = relationshipRowParts(rel, includeRelationshipWeight, attributeKeys)
            val row = rowParts.joinToString(columnDelimiter) { escapeContextCell(it, columnDelimiter) } + "\n"
            val rowTokens = tokenCount(row)
            if (tokenCount(builder.toString() + row) > tokenBudget) break
            builder.append(row)
            tokens += rowTokens
            val record =
                buildRelationshipRecord(
                    rel = rel,
                    headers = headers,
                    includeWeight = includeRelationshipWeight,
                    attributeKeys = attributeKeys,
                    inContext = true,
                )
            includedIds += rel.id ?: rel.shortId.orEmpty()
            records += record
        }
        val text = if (records.isEmpty()) "" else builder.toString().trimEnd()
        if (records.isNotEmpty()) contextRecords["relationships"] = records.toMutableList()
        if (returnCandidateContext) {
            val candidateRecords =
                candidateRelationships.map { rel ->
                    buildRelationshipRecord(
                        rel = rel,
                        headers = headers,
                        includeWeight = includeRelationshipWeight,
                        attributeKeys = attributeKeys,
                        inContext = (rel.id ?: rel.shortId.orEmpty()) in includedIds,
                    )
                }
            contextRecords["relationships"] = candidateRecords.toMutableList()
        }
        return if (text.isBlank()) "" to 0 else text to tokens
    }

    /**
     * Selects and orders relationships relevant to the given set of entity identifiers, preferring links that
     * connect two selected entities and then the highest-priority external links.
     *
     * @param selectedIdentifiers The set of entity ids to consider as the focal network.
     * @param externalBudget Total number of external relationships for the selected entities.
     * @param rankingAttribute The attribute name used to score and break ties when ordering relationships (for
     * example `"rank"` or `"weight"`).
     * @return A list containing all relationships between two selected entities (sorted by ranking), followed
     * by up to [externalBudget] external relationships (sorted by external endpoint
     * connectivity and then by the ranking attribute).
     */
    @Suppress("ReturnCount")
    private fun filterRelationships(
        selectedIdentifiers: Set<String>,
        externalBudget: Int,
        rankingAttribute: String,
    ): List<Relationship> {
        if (selectedIdentifiers.isEmpty()) return emptyList()

        val inNetwork =
            relationships
                .filter { rel -> rel.sourceId in selectedIdentifiers && rel.targetId in selectedIdentifiers }
                .sortedByDescending { relationshipRankingValue(it, rankingAttribute) }

        val outward = relationships.filter { it.sourceId in selectedIdentifiers && it.targetId !in selectedIdentifiers }
        val inward = relationships.filter { it.targetId in selectedIdentifiers && it.sourceId !in selectedIdentifiers }
        val outgoing = outward + inward
        if (outgoing.size <= 1) return inNetwork + outgoing.take(externalBudget)

        val distinctLinks = mutableMapOf<String, MutableSet<String>>()
        for (edge in outgoing) {
            val (external, internal) =
                if (edge.sourceId in selectedIdentifiers) edge.targetId to edge.sourceId else edge.sourceId to edge.targetId
            distinctLinks.getOrPut(external) { hashSetOf() }.add(internal)
        }
        val linkCounts = distinctLinks.mapValues { it.value.size }
        val sortedOutNetwork =
            outgoing.sortedWith(
                compareByDescending<Relationship> { relationshipLinkCount(it, selectedIdentifiers, linkCounts) }
                    .thenByDescending { relationshipRankingValue(it, rankingAttribute) },
            )
        return inNetwork + sortedOutNetwork.take(externalBudget)
    }

    private val hasRelationshipTypes = relationships.any { it.type.isNotBlank() }

    private fun relationshipHeaders(): MutableList<String> =
        mutableListOf("id", "source", "target").apply {
            if (hasRelationshipTypes) add("type")
            add("description")
        }

    /**
     * Build the ordered list of column values for a relationship row.
     *
     * The returned list contains, in order: short id (or id), source id, target id, type, description,
     * optionally the weight (when `includeWeight` is true), followed by attribute values in the same
     * order as `attributeKeys`.
     *
     * @param rel The relationship to serialize into row parts.
     * @param includeWeight If true, include the relationship's weight (empty string if missing).
     * @param attributeKeys Keys whose corresponding attribute values should be appended in order.
     * @return A list of string values representing the relationship row columns.
     */
    private fun relationshipRowParts(
        rel: Relationship,
        includeWeight: Boolean,
        attributeKeys: List<String>,
    ): List<String> {
        val rowParts =
            mutableListOf(
                rel.shortId ?: rel.id.orEmpty(),
                entityNames[rel.sourceId] ?: rel.sourceId,
                entityNames[rel.targetId] ?: rel.targetId,
            )
        if (hasRelationshipTypes) rowParts += rel.type
        rowParts += rel.description.orEmpty()
        if (includeWeight) rowParts += (rel.weight?.toString() ?: "")
        attributeKeys.forEach { key -> rowParts += (rel.attributes[key] ?: "") }
        return rowParts
    }

    /**
     * Builds a mutable record map representing a relationship row, keyed by the provided headers, and marks it
     * with an `in_context` flag.
     *
     * @param rel The Relationship to convert into row values.
     * @param headers The header names that will be used as keys in the resulting map; order must match the row
     * parts produced.
     * @param includeWeight When true, include the relationship's weight as one of the row parts.
     * @param attributeKeys Additional relationship attribute keys whose values will be appended to the row
     * parts in order.
     * @param inContext If true, sets the "in_context" key to "true"; otherwise sets it to "false".
     * @return A mutable map from header names to string values for the relationship row, with an added
     * "in_context" entry.
     */
    private fun buildRelationshipRecord(
        rel: Relationship,
        headers: List<String>,
        includeWeight: Boolean,
        attributeKeys: List<String>,
        inContext: Boolean,
    ): MutableMap<String, String> =
        headers.zip(relationshipRowParts(rel, includeWeight, attributeKeys)).toMap().toMutableMap().apply {
            this["in_context"] = if (inContext) "true" else "false"
        }

    /**
     * Get the link count for the endpoint of a relationship that lies outside the given set of selected entity IDs.
     *
     * @param relationship The relationship whose external endpoint is queried.
     * @param selectedIds Set of entity IDs considered "selected".
     * @param linkCounts Map from entity ID to its link count.
     * @return The link count for the relationship endpoint not in `selectedIds`, or `0` if not present in `linkCounts`.
     */
    private fun relationshipLinkCount(
        relationship: Relationship,
        selectedIds: Set<String>,
        linkCounts: Map<String, Int>,
    ): Int {
        val outNetworkEntity =
            if (relationship.sourceId !in selectedIds) {
                relationship.sourceId
            } else {
                relationship.targetId
            }
        return linkCounts[outNetworkEntity] ?: 0
    }

    /**
     * Compute a numeric ranking value for a relationship based on the specified ranking attribute.
     *
     * @param relationship The relationship whose ranking value is being extracted.
     * @param rankingAttribute The attribute name to use for ranking; supported values are `"rank"`, `"weight"`,
     * or any key present in the relationship's `attributes` map.
     * @return The numeric value of the chosen ranking attribute, or `0.0` if the attribute is missing or cannot
     * be parsed as a number.
     */
    private fun relationshipRankingValue(
        relationship: Relationship,
        rankingAttribute: String,
    ): Double =
        relationship.attributes[rankingAttribute]?.toDoubleOrNull()?.takeIf(Double::isFinite)
            ?: when (rankingAttribute.lowercase()) {
                "rank" -> relationship.rank?.takeIf(Double::isFinite) ?: 0.0
                "weight" -> relationship.weight?.takeIf(Double::isFinite) ?: 0.0
                else -> 0.0
            }

    /**
     * Produces candidate relationships that touch any of the provided entities, ordered by relevance.
     *
     * Returns relationships that involve any of the given entities, sorted first by the number of distinct connections
     * those relationships make to other (non-selected) entities and then by the numeric value of the specified
     * ranking attribute.
     *
     * @param selectedEntities Entities used to select and prioritize candidate relationships.
     * @param rankingAttribute Name of the relationship attribute used as a secondary numeric sort key (higher
     * values rank earlier).
     * @return A list of relationships touching the selected entities, sorted by (1) link count to non-selected
     * endpoints (descending) and (2) ranking attribute value (descending).
     */
    private fun sortedRelationshipsForCandidates(
        selectedEntities: List<Entity>,
        rankingAttribute: String,
    ): List<Relationship> {
        val selectedIds = selectedEntities.flatMap { listOf(it.id, it.name) }.toSet()
        return filterRelationships(selectedIds, Int.MAX_VALUE, rankingAttribute)
    }

    /**
     * Convert an entity's rank (or a fallback relationship-derived rank) into its string form.
     *
     * @param entity The entity whose rank is required.
     * @return The entity's rank as a string; uses `entity.rank` when present, otherwise the count of
     * relationships involving the entity converted to a string.
     */
    private fun entityRank(entity: Entity): String {
        val rankValue = entity.rank ?: relationshipCount(entity.id).toDouble()
        return rankValue.toString()
    }

    /**
     * Count how many relationships reference the given entity ID as either source or target.
     *
     * @param entityId The identifier of the entity to count relationships for.
     * @return The number of relationships that include the entity as a source or target.
     */
    private fun relationshipCount(entityId: String): Int =
        relationships.count { rel -> rel.sourceId == entityId || rel.targetId == entityId }

    /**
     * Builds the "Claims" section containing claims that reference any of the selected entities, constrained by
     * a token budget.
     *
     * @param selectedEntities Entities considered for inclusion (used to short-circuit when empty).
     * @param tokenBudget Maximum number of tokens allowed for the returned section.
     * @param topK Maximum number of matching claims to consider.
     * @param contextRecords Mutable map that will be populated with claim records (key "claims"); records
     * included in the section are marked with `in_context = "true"`. If `returnCandidateContext` is true, this
     * will contain all candidate claims with `in_context` flags set.
     * @param returnCandidateContext When true, populate `contextRecords["claims"]` with all candidate claims
     * (not only those that fit in the token budget) and mark which were included.
     * @param selectedIdentifiers Set of entity identifiers used to filter claims by subject or object.
     * @return Pair of the formatted claims section text and the number of tokens consumed by that section;
     * returns an empty string and 0 if no claims are included.
     */
    @Suppress("ReturnCount", "LongMethod")
    private fun buildClaimSection(
        selectedEntities: List<Entity>,
        tokenBudget: Int,
        topK: Int = 10,
        contextRecords: MutableMap<String, MutableList<MutableMap<String, String>>>,
        returnCandidateContext: Boolean = false,
        selectedIdentifiers: Set<String>,
    ): Pair<String, Int> {
        if (selectedEntities.isEmpty() || claims.isEmpty()) return "" to 0
        val shown = contextRecords["claim"].orEmpty().filter { it["in_context"] == "true" }.mapTo(hashSetOf()) { it["id"] }
        val represented =
            covariates
                .filterKeys { it.equals("claim", ignoreCase = true) }
                .values
                .flatten()
                .filter { it.subjectId in selectedIdentifiers && (it.shortId ?: it.id) in shown }

        fun representedClaim(claim: Claim): Boolean =
            represented.any { row ->
                val unit = claim.textUnitId ?: row.attributes["text_unit_id"]
                row.id.endsWith(claim.copy(textUnitId = unit).covariateId())
            }
        val selectedIds = selectedIdentifiers
        val filtered =
            claims
                .filter { claim -> (claim.subject in selectedIds || claim.`object` in selectedIds) && !representedClaim(claim) }
                .take(topK)
        if (filtered.isEmpty()) return "" to 0
        val header =
            listOf("subject", "object", "claim_type", "status", "description", "source_text")
                .joinToString(columnDelimiter)
        val builder = StringBuilder("-----Claims-----\n$header\n")
        var tokens = tokenCount(builder.toString())
        val records = mutableListOf<MutableMap<String, String>>()
        for (claim in filtered) {
            val row =
                listOf(
                    claim.subject,
                    claim.`object`,
                    claim.claimType,
                    claim.status,
                    claim.description,
                    claim.sourceText,
                ).joinToString(columnDelimiter) + "\n"
            val rowTokens = tokenCount(row)
            if (tokenCount(builder.toString() + row) > tokenBudget) break
            builder.append(row)
            tokens += rowTokens
            val record =
                mutableMapOf(
                    "subject" to claim.subject,
                    "object" to claim.`object`,
                    "claim_type" to claim.claimType,
                    "status" to claim.status,
                    "description" to claim.description,
                    "source_text" to claim.sourceText,
                    "in_context" to "true",
                )
            records += record
        }
        val text = if (records.isEmpty()) "" else builder.toString().trimEnd()
        if (records.isNotEmpty()) contextRecords["claims"] = records.toMutableList()
        // candidate claims retain ordering and mark out-of-context rows
        if (returnCandidateContext) {
            val candidateRecords =
                claims
                    .filter { claim -> (claim.subject in selectedIds || claim.`object` in selectedIds) && !representedClaim(claim) }
                    .map { claim ->
                        mutableMapOf(
                            "subject" to claim.subject,
                            "object" to claim.`object`,
                            "claim_type" to claim.claimType,
                            "status" to claim.status,
                            "description" to claim.description,
                            "source_text" to claim.sourceText,
                            "in_context" to
                                if (records.any { it["subject"] == claim.subject && it["object"] == claim.`object` }) "true" else "false",
                        )
                    }
            contextRecords["claims"] = candidateRecords.toMutableList()
        }
        return if (text.isBlank()) "" to 0 else text to tokens
    }

    /**
     * Builds a covariate section listing covariates for the given selected entities under a token budget.
     *
     * The section is formatted with a header row of column names followed by covariate rows until the token
     * budget is exhausted.
     *
     * @param covariateType The display name used for the section header and the key under which records are
     * stored in `contextRecords`.
     * @param covariateList The list of covariates to filter and format.
     * @param selectedEntities Entities used to select relevant covariates (matched by id or name).
     * @param tokenBudget Maximum tokens allowed for the produced section; rows that would exceed this budget
     * are omitted.
     * @param returnCandidateContext If true, `contextRecords` is populated with candidate records for all
     * matching covariates, each annotated with an `in_context` flag.
     * @param contextRecords Mutable map that will be updated with per-covariate records when any rows are
     * included or when `returnCandidateContext` is true.
     * @return A pair containing the formatted covariate section text and the token count consumed by that
     * section; returns an empty string and 0 tokens when no covariates are included.
     */
    @Suppress("ReturnCount", "LongParameterList", "CyclomaticComplexMethod")
    private fun buildCovariateSection(
        covariateType: String,
        covariateList: List<Covariate>,
        selectedEntities: List<Entity>,
        tokenBudget: Int,
        returnCandidateContext: Boolean,
        contextRecords: MutableMap<String, MutableList<MutableMap<String, String>>>,
    ): Pair<String, Int> {
        if (covariateList.isEmpty() || selectedEntities.isEmpty()) return "" to 0
        val selectedIds =
            selectedEntities
                .flatMap { listOf(it.id, it.name) }
                .toSet()
        val filtered = covariateList.filter { it.subjectId in selectedIds }
        if (filtered.isEmpty()) return "" to 0

        val attributeKeys =
            filtered
                .firstOrNull()
                ?.attributes
                ?.keys
                ?.toList() ?: emptyList()
        val headerParts = mutableListOf("id", "entity")
        headerParts.addAll(attributeKeys)
        val header = headerParts.joinToString(columnDelimiter)
        val builder = StringBuilder("-----$covariateType-----\n$header\n")
        var tokens = tokenCount(builder.toString())
        val records = mutableListOf<MutableMap<String, String>>()

        for (covariate in filtered) {
            val cells = mutableListOf(covariate.shortId ?: covariate.id, entityNames[covariate.subjectId] ?: covariate.subjectId)
            attributeKeys.forEach { key -> cells += (covariate.attributes[key] ?: "") }
            val row = cells.joinToString(columnDelimiter) { escapeContextCell(it, columnDelimiter) } + "\n"
            val rowTokens = tokenCount(row)
            if (tokenCount(builder.toString() + row) > tokenBudget) break
            builder.append(row)
            tokens += rowTokens
            records +=
                headerParts
                    .zip(cells)
                    .toMap()
                    .toMutableMap()
                    .apply { this["in_context"] = "true" }
        }
        val text = if (records.isEmpty()) "" else builder.toString().trimEnd()
        if (records.isNotEmpty()) contextRecords[covariateType.lowercase()] = records.toMutableList()

        if (returnCandidateContext) {
            val candidateRecords =
                filtered.map { covariate ->
                    val cells = mutableListOf(covariate.shortId ?: covariate.id, entityNames[covariate.subjectId] ?: covariate.subjectId)
                    attributeKeys.forEach { key -> cells += (covariate.attributes[key] ?: "") }
                    val record = headerParts.zip(cells).toMap().toMutableMap()
                    val inContext = records.any { it["id"] == (covariate.shortId ?: covariate.id) && it["in_context"] == "true" }
                    record["in_context"] = if (inContext) "true" else "false"
                    record
                }
            contextRecords[covariateType.lowercase()] = candidateRecords.toMutableList()
        }
        return if (text.isBlank()) "" to 0 else text to tokens
    }

    /**
     * Builds a community reports section listing community reports that match the provided entities within a
     * token budget.
     *
     * The section contains a header and one row per included community report; matching reports are selected by
     * membership and minimum rank, ordered by number of matched entities and report rank, and truncated when
     * the token budget is reached. When requested, candidate records for all matching reports (with
     * `in_context` flags) are written to `contextRecords["reports"]`.
     *
     * @param selectedEntities Entities used to determine which communities match.
     * @param tokenBudget Maximum number of tokens allowed for the returned section text.
     * @param useCommunitySummary If true, include each report's summary in the section; otherwise include the
     * full content when available.
     * @param includeRank If true, append the report rank as a column.
     * @param minCommunityRank Minimum report rank required for inclusion.
     * @param topK Maximum number of community reports to consider for inclusion.
     * @param returnCandidateContext If true, populate `contextRecords["reports"]` with candidate entries for
     * all matching reports and mark which were included (`in_context` = "true"/"false").
     * @param contextRecords Mutable map that will be updated with per-section record entries under the
     * "reports" key when any candidate or included records exist.
     * @return A pair where the first element is the formatted reports section (empty string if nothing was
     * included) and the second element is the token count of that section.
     */
    @Suppress("ReturnCount", "LongParameterList", "UnusedParameter", "LongMethod", "CyclomaticComplexMethod")
    private fun buildCommunitySection(
        selectedEntities: List<Entity>,
        tokenBudget: Int,
        useCommunitySummary: Boolean,
        includeRank: Boolean,
        minCommunityRank: Int,
        topK: Int = 5,
        returnCandidateContext: Boolean,
        contextRecords: MutableMap<String, MutableList<MutableMap<String, String>>>,
    ): Pair<String, Int> {
        if (selectedEntities.isEmpty() || communityReports.isEmpty()) return "" to 0
        val byEntity = communities.groupBy { it.entityId }
        val communityMatches =
            selectedEntities
                .flatMap { entity ->
                    (
                        entity.communityIds + byEntity[entity.id].orEmpty().map { it.communityId } +
                            byEntity[entity.name].orEmpty().map { it.communityId }
                    ).distinct()
                }.groupingBy { it }
                .eachCount()

        val reportsByCommunity = communityReports.associateBy { it.communityId }
        val selected =
            communityMatches.keys
                .mapNotNull(reportsByCommunity::get)
                .filter { report -> report.rank?.let { it.isFinite() && it >= minCommunityRank } == true }
                .sortedWith(
                    compareByDescending<CommunityReport> { communityMatches[it.communityId] ?: 0 }
                        .thenByDescending { it.rank ?: 0.0 },
                ).take(topK)
        if (selected.isEmpty()) return "" to 0

        val attributeKeys =
            selected
                .firstOrNull()
                ?.attributes
                ?.keys
                ?.toList() ?: emptyList()
        val headerParts = mutableListOf("id", "title")
        headerParts.addAll(attributeKeys)
        headerParts += if (useCommunitySummary) "summary" else "content"
        if (includeRank) headerParts += "rank"
        val header = headerParts.joinToString(columnDelimiter)
        val builder = StringBuilder("-----Reports-----\n$header\n")
        var tokens = tokenCount(builder.toString())
        val includedIds = mutableSetOf<String>()
        val records = mutableListOf<MutableMap<String, String>>()

        for (report in selected) {
            val content = if (useCommunitySummary) report.summary else report.fullContent ?: report.summary
            val rowParts =
                mutableListOf(
                    report.shortId ?: report.id ?: report.communityId.toString(),
                    report.title ?: report.communityId.toString(),
                )
            attributeKeys.forEach { key -> rowParts += (report.attributes[key] ?: "") }
            rowParts += content
            if (includeRank) rowParts += (report.rank?.toString() ?: "")
            val row = rowParts.joinToString(columnDelimiter) { escapeContextCell(it, columnDelimiter) } + "\n"
            val rowTokens = tokenCount(row)
            if (tokenCount(builder.toString() + row) > tokenBudget) break
            builder.append(row)
            tokens += rowTokens
            val record = headerParts.zip(rowParts).toMap().toMutableMap()
            record["in_context"] = "true"
            includedIds += report.id ?: report.shortId ?: report.communityId.toString()
            records += record
        }
        if (includeRank) records.sortByDescending { it["rank"]?.toDoubleOrNull() }
        val text =
            if (records.isEmpty()) {
                ""
            } else if (includeRank) {
                val rows =
                    records.joinToString("\n") { record ->
                        headerParts.joinToString(columnDelimiter) { escapeContextCell(record.getValue(it), columnDelimiter) }
                    }
                "-----Reports-----\n$header\n$rows"
            } else {
                builder.toString().trimEnd()
            }
        if (records.isNotEmpty()) contextRecords["reports"] = records

        if (returnCandidateContext) {
            val candidateRecords =
                communityReports
                    .filter { report -> communityMatches.containsKey(report.communityId) }
                    .sortedWith(
                        compareByDescending<CommunityReport> { communityMatches[it.communityId] ?: 0 }
                            .thenByDescending { it.rank ?: 0.0 },
                    ).map { report ->
                        val content = if (useCommunitySummary) report.summary else report.fullContent ?: report.summary
                        val rowParts =
                            mutableListOf(
                                report.shortId ?: report.id ?: report.communityId.toString(),
                                report.title ?: report.communityId.toString(),
                            )
                        attributeKeys.forEach { key -> rowParts += (report.attributes[key] ?: "") }
                        rowParts += content
                        if (includeRank) rowParts += (report.rank?.toString() ?: "")
                        val record = headerParts.zip(rowParts).toMap().toMutableMap()
                        record["in_context"] =
                            if ((report.id ?: report.shortId ?: report.communityId.toString()) in includedIds) "true" else "false"
                        record
                    }
            contextRecords["reports"] = candidateRecords.toMutableList()
        }
        return if (text.isBlank()) "" to 0 else text to tokens
    }

    /**
     * Builds the "Sources" section listing source IDs and text snippets relevant to the provided entities,
     * constrained by a token budget, and collects corresponding query context chunks and context records.
     *
     * The method selects primary text units associated with the given entities (or falls back to text units
     * linked by entity-related relationships or an embedding-based fallback), formats rows as `source_id|text`,
     * and includes as many rows as fit within `tokenBudget`. For each included row a QueryContextChunk and a
     * context record with `in_context = "true"` are produced. If `returnCandidateContext` is true, the
     * contextRecords entry for "sources" will contain all candidate sources with `in_context` set to `"true"`
     * for included rows and `"false"` for excluded candidates.
     *
     * @param selectedEntities Entities to derive relevant sources from.
     * @param tokenBudget Maximum allowed token count for the resulting section (header + rows).
     * @param returnCandidateContext When true, populate `contextRecords["sources"]` with all candidate sources
     *   and an `in_context` flag indicating which were included in the final section.
     * @param contextRecords Mutable map that will be updated with source context records under the key "sources".
     * @return A SourceSection containing the formatted section string (empty if no rows fit) and the list of
     *   QueryContextChunk objects for each included source.
     */
    @Suppress("LongMethod", "CyclomaticComplexMethod")
    private suspend fun buildSourceSection(
        selectedEntities: List<Entity>,
        tokenBudget: Int,
        returnCandidateContext: Boolean,
        contextRecords: MutableMap<String, MutableList<MutableMap<String, String>>>,
    ): SourceSection {
        if (selectedEntities.isEmpty() || textUnits.isEmpty()) return SourceSection("", emptyList())
        val selectedIds = selectedEntities.map { it.id }.toSet()
        val chunkIds =
            selectedEntities
                .flatMap { it.sourceChunkId.split(",").map(String::trim) }
                .toMutableSet()
        relationships
            .filter { rel -> rel.sourceId in selectedIds || rel.targetId in selectedIds }
            .forEach { rel -> chunkIds += rel.sourceChunkId.split(",").map(String::trim) }

        val textUnitsById = textUnits.associateBy { it.id }
        val byEndpoint = mutableMapOf<String, MutableList<Relationship>>()
        for (relationship in relationships) {
            byEndpoint.getOrPut(relationship.sourceId) { mutableListOf() }.add(relationship)
            if (relationship.sourceId != relationship.targetId) {
                byEndpoint.getOrPut(relationship.targetId) { mutableListOf() }.add(relationship)
            }
        }
        val seenUnits = hashSetOf<String>()
        val unitInfo =
            selectedEntities
                .flatMapIndexed { index, entity ->
                    val entityRelationships =
                        (byEndpoint[entity.id].orEmpty() + byEndpoint[entity.name].orEmpty()).distinct()
                    val relationshipIds = entityRelationships.mapNotNullTo(hashSetOf()) { it.id }
                    val counts = entityRelationships.flatMap { it.textUnitIds.distinct() }.groupingBy { it }.eachCount()
                    entity.textUnitIds.mapNotNull { id ->
                        val unit = textUnitsById[id] ?: return@mapNotNull null
                        if (!seenUnits.add(id)) return@mapNotNull null
                        val count =
                            if (unit.relationshipIds.isEmpty()) {
                                counts[id] ?: 0
                            } else {
                                unit.relationshipIds.count { it in relationshipIds }
                            }
                        Triple(unit, index, count)
                    }
                }.sortedWith(compareBy<Triple<TextUnit, Int, Int>> { it.second }.thenByDescending { it.third })

        val primaryUnits =
            if (unitInfo.isNotEmpty()) {
                unitInfo.map { it.first }
            } else {
                textUnits.filter { it.chunkId in chunkIds }
            }
        val candidates =
            if (primaryUnits.isNotEmpty()) {
                primaryUnits.map { it.id to it.text }
            } else {
                selectTextContext(tokenBudget, selectedEntities)
            }
        if (candidates.isEmpty()) return SourceSection("", emptyList())

        val fields =
            listOf("id", "text") +
                (textUnitsById[candidates.first().first]?.attributes.orEmpty().keys - setOf("id", "text", "source_id", "in_context"))
        val header = fields.joinToString(columnDelimiter)
        val builder = StringBuilder("-----Sources-----\n$header\n")
        val chunks = mutableListOf<QueryContextChunk>()
        val records = mutableListOf<MutableMap<String, String>>()

        fun cells(
            id: String,
            text: String,
        ): List<String> {
            val unit = textUnitsById[id]
            return listOf(unit?.shortId ?: id, text) + fields.drop(2).map { unit?.attributes?.get(it).orEmpty() }
        }

        fun record(
            id: String,
            values: List<String>,
            included: Boolean,
        ): MutableMap<String, String> =
            fields.zip(values).toMap().toMutableMap().apply {
                this["source_id"] = id
                this["in_context"] = included.toString()
            }

        for ((id, text) in candidates) {
            val values = cells(id, text)
            val row = values.joinToString(columnDelimiter) { escapeContextCell(it, columnDelimiter) } + "\n"
            if (tokenCount(builder.toString() + row) > tokenBudget) break
            builder.append(row)
            chunks += QueryContextChunk(id = id, text = text, score = 1.0)
            records += record(id, values, true)
        }

        val section = builder.toString().trimEnd()
        if (returnCandidateContext) {
            val candidatesById = candidates.toMap()
            val includedIds = chunks.mapTo(hashSetOf()) { it.id }
            contextRecords["sources"] =
                textUnits
                    .mapNotNull { unit ->
                        candidatesById[unit.id]?.let { record(unit.id, cells(unit.id, it), unit.id in includedIds) }
                    }.toMutableList()
        } else if (records.isNotEmpty()) {
            contextRecords["sources"] = records
        }

        return if (chunks.isEmpty()) SourceSection("", chunks) else SourceSection(section, chunks)
    }

    /**
     * Selects text units most relevant to the provided entities, formatted as (sourceId, text) rows that fit
     * within a token budget.
     *
     * @param tokenBudget Maximum number of tokens allowed for the assembled source rows (including header).
     * @param selectedEntities Entities whose names are used to form a query embedding for relevance scoring;
     * when empty, units are treated with equal (zero) relevance.
     * @return Ordered list of (sourceId, text) pairs representing the selected text units, sorted by descending
     * relevance and truncated to respect the token budget.
     */
    private suspend fun selectTextContext(
        tokenBudget: Int,
        selectedEntities: List<Entity>,
    ): List<Pair<String, String>> {
        val queryEmbedding =
            if (selectedEntities.isNotEmpty()) {
                val entityText = selectedEntities.joinToString(" ") { it.name }
                embed(entityText)
            } else {
                null
            }
        val byChunkId = textUnits.associateBy { it.chunkId }
        val scored =
            textEmbeddings
                .mapNotNull { embedding ->
                    val unit = byChunkId[embedding.chunkId] ?: return@mapNotNull null
                    val score = queryEmbedding?.let { cosineSimilarity(it, embedding.vector) } ?: 0.0
                    Triple(unit.id, unit.text, score)
                }.sortedByDescending { it.third }
        val rows = mutableListOf<Pair<String, String>>()
        var tokens = tokenCount("source_id$columnDelimiter${"text"}\n")
        for ((id, text, _) in scored) {
            val candidateRow = "$id$columnDelimiter$text\n"
            val rowTokens = tokenCount(candidateRow)
            if (tokens + rowTokens > tokenBudget) break
            tokens += rowTokens
            rows += id to text
        }
        return rows
    }

    /**
     * Requests an embedding for the given text from the embedding model.
     *
     * @return A list of doubles representing the embedding vector, or `null` if an embedding could not be obtained.
     */
    private suspend fun embed(text: String): List<Double>? =
        withContext(Dispatchers.IO) {
            runCatching {
                embeddingModel.embedQuery(text).map(Float::toDouble)
            }.getOrElse { error ->
                if (error is kotlinx.coroutines.CancellationException) throw error
                null
            }
        }

    /**
     * Counts the number of tokens in the given text.
     *
     * @return The number of tokens in the text.
     */
    private fun tokenCount(text: String): Int = encoding.countTokensOrdinary(text)

    /**
     * Compute the cosine similarity between two numeric vectors.
     *
     * Returns a value between -1.0 and 1.0 that measures the directional similarity of the vectors;
     * 1.0 indicates identical direction, -1.0 indicates opposite direction.
     * If either input is empty, lengths differ, or either vector has zero magnitude, returns 0.0.
     *
     * @param a First vector.
     * @param b Second vector.
     * @return Cosine similarity score between `a` and `b`, or 0.0 for invalid or zero-magnitude inputs.
     */
    private fun cosineSimilarity(
        a: List<Double>,
        b: List<Double>,
    ): Double {
        if (a.isEmpty() || b.isEmpty() || a.size != b.size) return 0.0
        var dot = 0.0
        var magA = 0.0
        var magB = 0.0
        for (i in a.indices) {
            dot += a[i] * b[i]
            magA += a[i] * a[i]
            magB += b[i] * b[i]
        }
        val denom = kotlin.math.sqrt(magA) * kotlin.math.sqrt(magB)
        return if (denom == 0.0) 0.0 else dot / denom
    }

    /**
     * Formats a section block with a delimited title, a header line, and row content.
     *
     * @return The concatenated section string in the form:
     * "-----<title>-----\n<header>\n<rows>"
     */
    private fun buildSection(
        title: String,
        header: String,
        rows: String,
    ): String = "-----$title-----\n$header\n$rows"

    /**
     * Creates a QueryContextChunk representing the given entity for inclusion in query context.
     *
     * @param entity The entity to convert into a context chunk.
     * @return A QueryContextChunk with the entity's id as `id`, the entity's name as `text`, and a score of `1.0`.
     */
    private fun entityChunk(entity: Entity): QueryContextChunk = QueryContextChunk(id = entity.id, text = entity.name, score = 1.0)

    /**
     * Context section composed of source chunks.
     *
     * @property section Section title.
     * @property chunks Context chunks included in the section.
     */
    data class SourceSection(
        val section: String,
        val chunks: List<QueryContextChunk>,
    )

    private val encoding: Encoding by lazy {
        Encodings.newLazyEncodingRegistry().getEncoding(EncodingType.CL100K_BASE)
    }
}
