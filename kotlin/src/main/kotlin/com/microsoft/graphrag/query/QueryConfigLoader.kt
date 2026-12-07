package com.microsoft.graphrag.query

import com.fasterxml.jackson.annotation.JsonAlias
import com.fasterxml.jackson.annotation.JsonIgnoreProperties
import com.fasterxml.jackson.annotation.JsonProperty
import com.microsoft.graphrag.prompts.query.QUESTION_SYSTEM_PROMPT
import com.microsoft.graphrag.query.DriftSearchEngine.Companion.DEFAULT_DRIFT_PRIMER_PROMPT
import com.microsoft.graphrag.query.DriftSearchEngine.Companion.DEFAULT_DRIFT_REDUCE_PROMPT
import com.microsoft.graphrag.query.GlobalSearchEngine.Companion.DEFAULT_GENERAL_KNOWLEDGE_INSTRUCTION
import com.microsoft.graphrag.query.GlobalSearchEngine.Companion.DEFAULT_MAP_SYSTEM_PROMPT
import com.microsoft.graphrag.query.GlobalSearchEngine.Companion.DEFAULT_REDUCE_SYSTEM_PROMPT
import io.github.oshai.kotlinlogging.KotlinLogging
import tools.jackson.databind.DeserializationFeature
import tools.jackson.databind.ObjectMapper
import tools.jackson.dataformat.yaml.YAMLFactory
import tools.jackson.dataformat.yaml.YAMLMapper
import tools.jackson.module.kotlin.kotlinModule
import java.nio.file.Files
import java.nio.file.Path

/**
 * Fully resolved query configuration for a project.
 *
 * @property root Project root directory.
 * @property indexes List of available query indexes.
 * @property defaultChatModel Default chat model configuration.
 * @property defaultEmbeddingModel Default embedding model name.
 * @property basic Basic search configuration.
 * @property local Local search configuration.
 * @property global Global search configuration.
 * @property drift Drift search configuration.
 * @property questionPrompt Prompt template used for question generation.
 */
data class QueryConfig(
    val root: Path,
    val indexes: List<QueryIndexConfig>,
    val defaultChatModel: QueryModelConfig?,
    val defaultEmbeddingModel: String?,
    val basic: BasicSearchConfig,
    val local: LocalSearchConfig,
    val global: GlobalSearchConfig,
    val drift: DriftSearchConfig,
    val questionPrompt: String,
    val embeddingConfigs: Map<String, QueryModelConfig> = emptyMap(),
    val concurrentRequests: Int = 32,
    val remoteVectors: RemoteVectorConfig? = null,
)

/**
 * Defines a named index location for querying.
 *
 * @property name Human-readable index name.
 * @property path Filesystem path to the index output directory.
 */
data class QueryIndexConfig(
    val name: String,
    val path: Path,
    val blob: QueryBlobStorage? = null,
    val lanceStore: QueryLanceStore? = null,
)

/**
 * Chat model configuration and tuning parameters.
 *
 * @property model Model name or identifier.
 * @property params Optional parameter overrides for the model.
 */
data class QueryModelConfig(
    val model: String?,
    val params: ModelParams = ModelParams(),
    val connection: QueryModelConnection = QueryModelConnection(),
)

/**
 * Configuration for basic search mode.
 *
 * @property prompt System prompt template.
 * @property chat Chat model configuration to use.
 * @property embeddingModel Embedding model name to use.
 * @property k Number of nearest neighbors to include.
 * @property maxContextTokens Maximum tokens allowed in the built context.
 */
data class BasicSearchConfig(
    val prompt: String,
    val chat: QueryModelConfig?,
    val embeddingModel: String?,
    val k: Int,
    val maxContextTokens: Int,
)

/**
 * Configuration for local search mode.
 *
 * @property prompt System prompt template.
 * @property chat Chat model configuration to use.
 * @property embeddingModel Embedding model name to use.
 * @property textUnitProp Proportion of text units to include.
 * @property communityProp Proportion of community context to include.
 * @property conversationHistoryMaxTurns Max turns of conversation history to keep.
 * @property topKEntities Number of entities to include.
 * @property topKRelationships Number of relationships to include.
 * @property maxContextTokens Maximum tokens allowed in the built context.
 */
data class LocalSearchConfig(
    val prompt: String,
    val chat: QueryModelConfig?,
    val embeddingModel: String?,
    val textUnitProp: Double,
    val communityProp: Double,
    val conversationHistoryMaxTurns: Int,
    val topKEntities: Int,
    val topKRelationships: Int,
    val maxContextTokens: Int,
)

/**
 * Configuration for dynamic community selection in global search.
 *
 * @property threshold Minimum number of members to keep a community.
 * @property keepParent Whether to include parent communities in selection.
 * @property numRepeats Number of dynamic selection passes.
 * @property useSummary Whether to use community summaries when selecting.
 * @property maxLevel Maximum depth to search.
 */
data class DynamicCommunityConfig(
    val threshold: Int,
    val keepParent: Boolean,
    val numRepeats: Int,
    val useSummary: Boolean,
    val maxLevel: Int,
)

/**
 * Configuration for global search mode.
 *
 * @property mapPrompt System prompt used for the map step.
 * @property reducePrompt System prompt used for the reduce step.
 * @property knowledgePrompt Optional prompt used for general knowledge.
 * @property chat Chat model configuration to use.
 * @property embeddingModel Embedding model name to use.
 * @property allowGeneralKnowledge Whether the model may answer from general knowledge.
 * @property mapMaxLength Maximum length of map results.
 * @property reduceMaxLength Maximum length of reduce results.
 * @property maxContextTokens Maximum tokens allowed in the built context.
 * @property dataMaxTokens Maximum tokens allowed for data payloads.
 * @property dynamic Dynamic community selection parameters.
 */
data class GlobalSearchConfig(
    val mapPrompt: String,
    val reducePrompt: String,
    val knowledgePrompt: String?,
    val chat: QueryModelConfig?,
    val embeddingModel: String?,
    val allowGeneralKnowledge: Boolean,
    val mapMaxLength: Int,
    val reduceMaxLength: Int,
    val maxContextTokens: Int,
    val dataMaxTokens: Int,
    val dynamic: DynamicCommunityConfig,
)

/**
 * Configuration for drift search mode.
 *
 * @property prompt System prompt for the primer step.
 * @property reducePrompt System prompt for the reduce step.
 * @property chat Chat model configuration to use.
 * @property embeddingModel Embedding model name to use.
 * @property maxIterations Maximum number of follow-up iterations.
 */
data class DriftSearchConfig(
    val prompt: String,
    val reducePrompt: String,
    val chat: QueryModelConfig?,
    val embeddingModel: String?,
    val maxIterations: Int,
    val primerReportLimit: Int = 20,
    val localPrompt: String? = null,
    val primerFolds: Int = 5,
    val concurrency: Int = 32,
    val dataMaxTokens: Int = 12_000,
    val primerMaxTokens: Int? = null,
    val reduceTemperature: Double = 0.0,
    val reduceMaxTokens: Int? = null,
    val reduceMaxCompletionTokens: Int? = null,
    val localOptions: DriftLocalOptions = DriftLocalOptions(),
)

/** Context budget for local actions in the DRIFT planner. */
data class DriftLocalOptions(
    @param:JsonProperty("local_search_text_unit_prop") val textUnitProp: Double = 0.9,
    @param:JsonProperty("local_search_community_prop") val communityProp: Double = 0.1,
    @param:JsonProperty("local_search_top_k_mapped_entities") val topKEntities: Int = 10,
    @param:JsonProperty("local_search_top_k_relationships") val topKRelationships: Int = 10,
    @param:JsonProperty("local_search_max_data_tokens") val maxContextTokens: Int = 12_000,
    @param:JsonProperty("local_search_temperature") val temperature: Double = 0.0,
    @param:JsonProperty("local_search_top_p") val topP: Double = 1.0,
    @param:JsonProperty("local_search_llm_max_gen_tokens") val maxTokens: Int? = null,
    @param:JsonProperty("local_search_llm_max_gen_completion_tokens") val maxCompletionTokens: Int? = null,
)

/**
 * Loads and resolves query configuration from a settings file.
 */
object QueryConfigLoader {
    private const val DEFAULT_CHAT_ID = "default_chat_model"
    private const val DEFAULT_EMBEDDING_ID = "default_embedding_model"
    private val logger = KotlinLogging.logger {}
    private val mapper: ObjectMapper =
        YAMLMapper
            .builder(YAMLFactory())
            .addModule(kotlinModule {})
            .configure(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES, false)
            .build()

    /**
     * Builds a QueryConfig for the given project root by loading and merging configuration from a settings file.
     *
     * Searches the root for settings.yaml, settings.yml, or settings.json unless configPath is supplied.
     * If no settings file is available, defaults are based on the root and the supplied output directories.
     *
     * @param root The filesystem root path for the project; used to resolve relative paths in the configuration.
     * @param configPath Optional explicit path to a settings file; when null the loader looks for
     * `settings.yaml` under `root`.
     * @param overrideOutputDirs Optional list of output directories that override outputs declared in the
     * settings file.
     * @return A fully populated QueryConfig containing resolved root, index configurations, default
     * chat/embedding models,
     * and the assembled BasicSearchConfig, LocalSearchConfig, GlobalSearchConfig, DriftSearchConfig, and
     * question prompt.
     */
    @Suppress("LongMethod", "CyclomaticComplexMethod", "ReturnCount")
    fun load(
        root: Path,
        configPath: Path?,
        overrideOutputDirs: List<Path> = emptyList(),
    ): QueryConfig {
        val resolvedRoot = root.toAbsolutePath().normalize()
        val settingsPath = findSettings(resolvedRoot, configPath)
        val overrideDirs = overrideOutputDirs.map { it.toAbsolutePath().normalize() }

        if (settingsPath == null) {
            val indexes = buildIndexConfigs(resolvedRoot, null, overrideDirs)
            return defaultConfig(resolvedRoot, indexes)
        }

        val (raw, driftLocal) =
            runCatching {
                val tree = mapper.readTree(settingsPath.toFile())
                val driftNode = tree.get("drift_search")
                val local = driftNode?.takeIf { it.isObject }?.let { mapper.treeToValue(it, DriftLocalOptions::class.java) }
                mapper.treeToValue(tree, RawConfig::class.java) to (local ?: DriftLocalOptions())
            }.getOrElse {
                throw IllegalArgumentException("Failed to parse settings file: $settingsPath")
            }

        val configRoot = raw.rootDir?.let { resolvedRoot.resolve(it).normalize() } ?: resolvedRoot
        val indexes = buildIndexConfigs(configRoot, raw, overrideDirs)

        val completionModels = raw.models + raw.completionModels
        val embeddingModels = raw.models + raw.embeddingModels
        val defaultChatId = if (raw.completionModels.isEmpty()) DEFAULT_CHAT_ID else "default_completion_model"
        val defaultChat = resolveModel(completionModels, null, defaultChatId)
        val defaultEmbedding = resolveModel(embeddingModels, null, DEFAULT_EMBEDDING_ID)
        val embeddingConfigs =
            mapOf(
                "basic" to raw.basicSearch?.embeddingModelId,
                "local" to raw.localSearch?.embeddingModelId,
                "global" to raw.globalSearch?.embeddingModelId,
                "drift" to raw.driftSearch?.embeddingModelId,
            ).mapNotNull { (mode, id) ->
                resolveModel(embeddingModels, id, DEFAULT_EMBEDDING_ID)?.let { mode to it }
            }.toMap()

        val basicPrompt = loadPrompt(configRoot, raw.basicSearch?.prompt, DEFAULT_BASIC_SEARCH_SYSTEM_PROMPT)
        val localPrompt = loadPrompt(configRoot, raw.localSearch?.prompt, DEFAULT_LOCAL_SEARCH_SYSTEM_PROMPT)
        val globalMapPrompt = loadPrompt(configRoot, raw.globalSearch?.mapPrompt, DEFAULT_MAP_SYSTEM_PROMPT)
        val globalReducePrompt = loadPrompt(configRoot, raw.globalSearch?.reducePrompt, DEFAULT_REDUCE_SYSTEM_PROMPT)
        val knowledgePrompt = raw.globalSearch?.knowledgePrompt?.let { loadPrompt(configRoot, it, DEFAULT_GENERAL_KNOWLEDGE_INSTRUCTION) }
        val driftPrompt = loadPrompt(configRoot, raw.driftSearch?.prompt, DRIFT_LOCAL_SYSTEM_PROMPT)
        val primerPrompt = loadPrompt(configRoot, raw.driftSearch?.primerPrompt, DEFAULT_DRIFT_PRIMER_PROMPT)
        val driftReducePrompt = loadPrompt(configRoot, raw.driftSearch?.reducePrompt, DEFAULT_DRIFT_REDUCE_PROMPT)
        val questionPrompt = loadPrompt(configRoot, raw.questionGenPrompt, QUESTION_SYSTEM_PROMPT)

        val basic =
            BasicSearchConfig(
                prompt = basicPrompt,
                chat = resolveModel(completionModels, raw.basicSearch?.chatModelId, defaultChatId),
                embeddingModel = embeddingConfigs["basic"]?.model,
                k = raw.basicSearch?.k ?: 10,
                maxContextTokens = raw.basicSearch?.maxContextTokens ?: 12_000,
            )

        val local =
            LocalSearchConfig(
                prompt = localPrompt,
                chat = resolveModel(completionModels, raw.localSearch?.chatModelId, defaultChatId),
                embeddingModel = embeddingConfigs["local"]?.model,
                textUnitProp = raw.localSearch?.textUnitProp ?: 0.5,
                communityProp = raw.localSearch?.communityProp ?: 0.15,
                conversationHistoryMaxTurns = raw.localSearch?.conversationHistoryMaxTurns ?: 5,
                topKEntities = raw.localSearch?.topKEntities ?: 10,
                topKRelationships = raw.localSearch?.topKRelationships ?: 10,
                maxContextTokens = raw.localSearch?.maxContextTokens ?: 12_000,
            )

        val dynamic =
            DynamicCommunityConfig(
                threshold = raw.globalSearch?.dynamicSearchThreshold ?: 1,
                keepParent = raw.globalSearch?.dynamicSearchKeepParent ?: false,
                numRepeats = raw.globalSearch?.dynamicSearchNumRepeats ?: 1,
                useSummary = raw.globalSearch?.dynamicSearchUseSummary ?: false,
                maxLevel = raw.globalSearch?.dynamicSearchMaxLevel ?: 2,
            )

        val global =
            GlobalSearchConfig(
                mapPrompt = globalMapPrompt,
                reducePrompt = globalReducePrompt,
                knowledgePrompt = knowledgePrompt,
                chat = resolveModel(completionModels, raw.globalSearch?.chatModelId, defaultChatId),
                embeddingModel = embeddingConfigs["global"]?.model,
                allowGeneralKnowledge =
                    raw.globalSearch?.allowGeneralKnowledge
                        ?: (raw.completionModels.isEmpty() && raw.globalSearch?.knowledgePrompt != null),
                mapMaxLength = raw.globalSearch?.mapMaxLength ?: 1_000,
                reduceMaxLength = raw.globalSearch?.reduceMaxLength ?: 2_000,
                maxContextTokens = raw.globalSearch?.maxContextTokens ?: 12_000,
                dataMaxTokens = raw.globalSearch?.dataMaxTokens ?: 12_000,
                dynamic = dynamic,
            )

        val drift =
            DriftSearchConfig(
                prompt = if (raw.driftSearch?.primerPrompt == null && "{community_reports}" in driftPrompt) driftPrompt else primerPrompt,
                reducePrompt = driftReducePrompt,
                chat = resolveModel(completionModels, raw.driftSearch?.chatModelId, defaultChatId),
                embeddingModel = embeddingConfigs["drift"]?.model,
                maxIterations = raw.driftSearch?.nDepth ?: 3,
                primerReportLimit = raw.driftSearch?.primerReportLimit ?: 20,
                localPrompt =
                    if ("{community_reports}" in driftPrompt &&
                        "{context_data}" !in driftPrompt
                    ) {
                        DRIFT_LOCAL_SYSTEM_PROMPT
                    } else {
                        driftPrompt
                    },
                primerFolds = raw.driftSearch?.primerFolds ?: 5,
                concurrency = raw.driftSearch?.concurrency ?: 32,
                dataMaxTokens = raw.driftSearch?.dataMaxTokens ?: 12_000,
                primerMaxTokens = raw.driftSearch?.primerMaxTokens,
                reduceTemperature = raw.driftSearch?.reduceTemperature ?: 0.0,
                reduceMaxTokens = raw.driftSearch?.reduceMaxTokens,
                reduceMaxCompletionTokens = raw.driftSearch?.reduceMaxCompletionTokens,
                localOptions = driftLocal,
            )

        return QueryConfig(
            root = configRoot,
            indexes = indexes,
            defaultChatModel = defaultChat,
            defaultEmbeddingModel = defaultEmbedding?.model,
            basic = basic,
            local = local,
            global = global,
            drift = drift,
            questionPrompt = questionPrompt,
            embeddingConfigs = embeddingConfigs,
            concurrentRequests = raw.concurrentRequests ?: 32,
            remoteVectors = raw.vectorStore?.remote(configRoot),
        )
    }

    internal fun loadIndexModels(settingsPath: Path?): Triple<Map<String, QueryModelConfig>, QueryModelConfig?, QueryModelConfig?> {
        if (settingsPath == null) return Triple(emptyMap(), null, null)
        val raw = mapper.readValue(settingsPath.toFile(), RawConfig::class.java)
        val completionModels = raw.models + raw.completionModels
        val defaultId = if (raw.completionModels.isEmpty()) DEFAULT_CHAT_ID else "default_completion_model"
        val chat =
            mapOf(
                "extract_graph" to raw.extractGraph?.completionModelId,
                "extract_claims" to raw.extractClaims?.completionModelId,
                "summarize_descriptions" to raw.summarizeDescriptions?.completionModelId,
                "community_reports" to raw.communityReports?.completionModelId,
            ).mapNotNull { (workflow, id) ->
                resolveModel(completionModels, id, defaultId)?.let { workflow to it }
            }.toMap()
        val embedding = resolveModel(raw.models + raw.embeddingModels, raw.embedText?.embeddingModelId, DEFAULT_EMBEDDING_ID)
        return Triple(chat, embedding, resolveModel(completionModels, null, defaultId))
    }

    /**
     * Build a QueryConfig populated with sensible defaults derived from the given root and index configurations.
     *
     * If `indexConfigs` is empty, a single default index at `sample-index/output` under `root` is used. The returned
     * configuration includes default chat and embedding models and default settings for basic, local, global, and drift
     * search behaviors as well as the question generation prompt.
     *
     * @param root The base filesystem path used to resolve default index locations.
     * @param indexConfigs A list of index configurations to include; may be empty to trigger the default index
     * creation.
     * @return A fully populated QueryConfig with provided or default indexes and default model/search settings.
     */
    @Suppress("LongMethod")
    private fun defaultConfig(
        root: Path,
        indexConfigs: List<QueryIndexConfig>,
    ): QueryConfig {
        val indexes =
            indexConfigs.ifEmpty {
                listOf(QueryIndexConfig("default", root.resolve("sample-index/output")))
            }
        val defaultChat = QueryModelConfig("gpt-4o-mini")
        val defaultEmbedding = "text-embedding-3-small"
        return QueryConfig(
            root = root,
            indexes = indexes,
            defaultChatModel = defaultChat,
            defaultEmbeddingModel = defaultEmbedding,
            basic =
                BasicSearchConfig(
                    prompt = DEFAULT_BASIC_SEARCH_SYSTEM_PROMPT,
                    chat = defaultChat,
                    embeddingModel = defaultEmbedding,
                    k = 10,
                    maxContextTokens = 12_000,
                ),
            local =
                LocalSearchConfig(
                    prompt = DEFAULT_LOCAL_SEARCH_SYSTEM_PROMPT,
                    chat = defaultChat,
                    embeddingModel = defaultEmbedding,
                    textUnitProp = 0.5,
                    communityProp = 0.15,
                    conversationHistoryMaxTurns = 5,
                    topKEntities = 10,
                    topKRelationships = 10,
                    maxContextTokens = 12_000,
                ),
            global =
                GlobalSearchConfig(
                    mapPrompt = DEFAULT_MAP_SYSTEM_PROMPT,
                    reducePrompt = DEFAULT_REDUCE_SYSTEM_PROMPT,
                    knowledgePrompt = DEFAULT_GENERAL_KNOWLEDGE_INSTRUCTION,
                    chat = defaultChat,
                    embeddingModel = defaultEmbedding,
                    allowGeneralKnowledge = false,
                    mapMaxLength = 1_000,
                    reduceMaxLength = 2_000,
                    maxContextTokens = 12_000,
                    dataMaxTokens = 12_000,
                    dynamic =
                        DynamicCommunityConfig(
                            threshold = 1,
                            keepParent = false,
                            numRepeats = 1,
                            useSummary = false,
                            maxLevel = 2,
                        ),
                ),
            drift =
                DriftSearchConfig(
                    prompt = DEFAULT_DRIFT_PRIMER_PROMPT,
                    reducePrompt = DEFAULT_DRIFT_REDUCE_PROMPT,
                    chat = defaultChat,
                    embeddingModel = defaultEmbedding,
                    maxIterations = 3,
                    localPrompt = DRIFT_LOCAL_SYSTEM_PROMPT,
                ),
            questionPrompt = QUESTION_SYSTEM_PROMPT,
        )
    }

    /**
     * Constructs index configurations using override directories, explicit outputs from the raw config, or
     * sensible defaults.
     *
     * When `overrideDirs` is non-empty it maps each provided path to an index (names are taken from the raw outputs by
     * position when available, otherwise from the directory name). If `overrideDirs` is empty but `raw.outputs`
     * is present
     * those entries are used. If `raw.output.baseDir` is set a single index named "output" is created from that base
     * directory. Otherwise a default "output" index at `configRoot/sample-index/output` is returned.
     *
     * Names are sanitized and returned paths are normalized (and absolute for overrides).
     *
     * @param configRoot Base directory used to resolve relative output/baseDir values from the raw configuration.
     * @param raw Parsed raw configuration that may contain `outputs` (multiple) or `output.baseDir` (single).
     * @param overrideDirs If non-empty, these explicit directories take precedence and each becomes an index entry.
     * @return A list of QueryIndexConfig instances with sanitized names and normalized paths.
     */
    @Suppress("ReturnCount")
    private fun buildIndexConfigs(
        configRoot: Path,
        raw: RawConfig?,
        overrideDirs: List<Path>,
    ): List<QueryIndexConfig> {
        if (overrideDirs.isNotEmpty()) {
            val namesFromConfig =
                raw
                    ?.outputs
                    ?.keys
                    ?.toList()
                    .orEmpty()
            return overrideDirs.mapIndexed { idx, path ->
                val derivedName = namesFromConfig.getOrNull(idx) ?: path.fileName?.toString().orEmpty()
                QueryIndexConfig(
                    name = sanitizeName(derivedName.ifBlank { "index${idx + 1}" }),
                    path = path.toAbsolutePath().normalize(),
                    lanceStore = raw?.vectorStore?.resolve(configRoot)?.takeIf { overrideDirs.size == 1 },
                )
            }
        }

        if (raw != null && raw.outputs.isNotEmpty()) {
            return raw.outputs.map { (name, storage) ->
                storage.resolve(
                    configRoot,
                    sanitizeName(name),
                    raw.vectorStore?.resolve(configRoot)?.takeIf { raw.outputs.size == 1 },
                )
            }
        }

        if (raw != null) {
            val storage = raw.outputStorage ?: raw.output ?: RawStorageConfig()
            return listOf(storage.resolve(configRoot, "output", raw.vectorStore?.resolve(configRoot)))
        }

        return listOf(QueryIndexConfig("output", configRoot.resolve("sample-index/output")))
    }

    private fun resolveModel(
        models: Map<String, RawModelConfig>,
        id: String?,
        defaultId: String,
    ): QueryModelConfig? {
        val raw = models[id ?: defaultId]
        require(id == null || raw != null) { "Unknown model ID: $id" }
        if (raw == null) return null
        val params =
            ModelParams(
                temperature = (raw.callArgs["temperature"] as? Number)?.toDouble() ?: raw.temperature,
                topP = (raw.callArgs["top_p"] as? Number)?.toDouble() ?: raw.topP,
                maxTokens = (raw.callArgs["max_tokens"] as? Number)?.toInt() ?: raw.maxTokens,
            )
        return QueryModelConfig(
            model = raw.model,
            params = params,
            connection =
                QueryModelConnection(
                    provider = raw.provider,
                    baseUrl = raw.apiBase,
                    apiKey = raw.apiKey,
                    apiVersion = raw.apiVersion,
                    deployment = raw.deployment,
                    authMethod = raw.authMethod,
                    maxCompletionTokens = (raw.callArgs["max_completion_tokens"] as? Number)?.toInt() ?: raw.maxCompletionTokens,
                    dimensions = (raw.callArgs["dimensions"] as? Number)?.toInt() ?: raw.dimensions,
                ),
        )
    }

    /**
     * Resolve a raw model entry by id and construct a corresponding QueryModelConfig.
     *
     * @param models Map of model ids to their raw configurations.
     * @param id The model id to resolve; if `null` or not present in `models`, the function returns `null`.
     * @return `QueryModelConfig` for the resolved model, or `null` if no matching entry exists. The returned
     * model's `ModelParams.maxTokens` is `raw.maxTokens` if present, otherwise `raw.maxCompletionTokens`. */
    private fun resolveModel(
        models: Map<String, RawModelConfig>,
        id: String?,
    ): QueryModelConfig? {
        val modelConfig = id?.let { models[it] } ?: return null
        val params =
            ModelParams(
                temperature = modelConfig.temperature,
                topP = modelConfig.topP,
                maxTokens = modelConfig.maxTokens ?: modelConfig.maxCompletionTokens,
            )
        return QueryModelConfig(modelConfig.model, params)
    }

    /**
     * Resolve the embedding model name from the raw configuration, falling back to the default embedding id.
     *
     * @param raw RawConfig containing model definitions.
     * @param id Optional embedding model id to look up; when null the default embedding id is used.
     * @return The embedding model name for `id` if defined, otherwise the model name for the default embedding
     * id, or `null` if neither is found.
     */
    private fun resolveEmbedding(
        raw: RawConfig,
        id: String?,
    ): String? {
        val targetId = id ?: DEFAULT_EMBEDDING_ID
        return raw.models[targetId]?.model ?: raw.models[DEFAULT_EMBEDDING_ID]?.model
    }

    /**
     * Loads a prompt from a file path resolved against `root`, or returns the provided fallback.
     *
     * @param root Base directory used to resolve `path` when `path` is relative.
     * @param path File path to the prompt; may be relative to `root` or absolute. If `null` or blank,
     * `fallback` is returned.
     * @param fallback Default prompt text to return when `path` is missing or the file cannot be read.
     * @return The prompt file contents if successfully read, otherwise `fallback`.
     */
    private fun loadPrompt(
        root: Path,
        path: String?,
        fallback: String,
    ): String {
        if (path.isNullOrBlank()) return fallback
        val resolved =
            runCatching { root.resolve(path).normalize() }
                .getOrDefault(Path.of(path).toAbsolutePath().normalize())
        return runCatching { Files.readString(resolved) }.getOrElse { error ->
            logger.warn { "Failed to load prompt at $resolved ($error); using default." }
            fallback
        }
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    private data class RawConfig(
        @param:JsonProperty("concurrent_requests") val concurrentRequests: Int? = null,
        @param:JsonProperty("root_dir") val rootDir: String? = null,
        val output: RawStorageConfig? = null,
        @param:JsonProperty("vector_store") val vectorStore: RawVectorStore? = null,
        @param:JsonProperty("output_storage") val outputStorage: RawStorageConfig? = null,
        val outputs: Map<String, RawStorageConfig> = emptyMap(),
        val models: Map<String, RawModelConfig> = emptyMap(),
        @param:JsonProperty("extract_graph") val extractGraph: RawIndexModels? = null,
        @param:JsonProperty("extract_claims") val extractClaims: RawIndexModels? = null,
        @param:JsonProperty("summarize_descriptions") val summarizeDescriptions: RawIndexModels? = null,
        @param:JsonProperty("community_reports") val communityReports: RawIndexModels? = null,
        @param:JsonProperty("embed_text") val embedText: RawIndexModels? = null,
        @param:JsonProperty("completion_models") val completionModels: Map<String, RawModelConfig> = emptyMap(),
        @param:JsonProperty("embedding_models") val embeddingModels: Map<String, RawModelConfig> = emptyMap(),
        @param:JsonProperty("basic_search") val basicSearch: RawBasicSearch? = null,
        @param:JsonProperty("local_search") val localSearch: RawLocalSearch? = null,
        @param:JsonProperty("global_search") val globalSearch: RawGlobalSearch? = null,
        @param:JsonProperty("drift_search") val driftSearch: RawDriftSearch? = null,
        @param:JsonProperty("question_gen_prompt") val questionGenPrompt: String? = null,
    )

    @JsonIgnoreProperties(ignoreUnknown = true)
    private data class RawIndexModels(
        @param:JsonProperty("completion_model_id") val completionModelId: String? = null,
        @param:JsonProperty("embedding_model_id") val embeddingModelId: String? = null,
    )

    @JsonIgnoreProperties(ignoreUnknown = true)
    private data class RawStorageConfig(
        @param:JsonProperty("base_dir") val baseDir: String? = null,
        val type: String = "file",
        @param:JsonProperty("connection_string") val connectionString: String? = null,
        @param:JsonProperty("account_url") val accountUrl: String? = null,
        @param:JsonProperty("container_name") val containerName: String? = null,
    ) {
        fun resolve(
            root: Path,
            name: String,
            lanceStore: QueryLanceStore?,
        ): QueryIndexConfig =
            when (type) {
                "file" -> {
                    QueryIndexConfig(name, root.resolve(baseDir ?: "output").normalize(), lanceStore = lanceStore)
                }

                "blob" -> {
                    QueryIndexConfig(
                        name,
                        root,
                        QueryBlobStorage(
                            connectionString,
                            accountUrl,
                            requireNotNull(containerName) { "Blob output storage requires container_name." },
                            baseDir.orEmpty(),
                            root,
                        ),
                        lanceStore,
                    )
                }

                else -> {
                    error("Unsupported query output storage type: $type. Use --data with a local copy.")
                }
            }
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    private data class RawVectorStore(
        val type: String? = null,
        val url: String? = null,
        @param:JsonProperty("api_key") val apiKey: String? = null,
        val audience: String? = null,
        @param:JsonProperty("connection_string") val connectionString: String? = null,
        @param:JsonProperty("database_name") val databaseName: String? = null,
        @param:JsonProperty("db_uri") val dbUri: String? = null,
        @param:JsonProperty("index_schema") val schemas: Map<String, RawVectorSchema> = emptyMap(),
    ) {
        private fun vectorSchemas(): Map<String, QueryVectorSchema> =
            schemas.mapValues { (name, schema) -> QueryVectorSchema(schema.indexName ?: name, schema.idField, schema.vectorField) }

        fun remote(root: Path): RemoteVectorConfig? {
            if (type == "azure_ai_search" || type == "cosmosdb") {
                return RemoteVectorConfig(type, url, apiKey, audience, connectionString, databaseName, vectorSchemas())
            }
            val uri = lanceUri(root) ?: return null
            return RemoteVectorConfig("lancedb", uri, null, null, null, null, vectorSchemas())
        }

        private fun lanceUri(root: Path): String? {
            if (type != "lancedb" || dbUri == null) return null
            val uri = QueryEnvironment(root).expand(dbUri)
            return uri.takeIf { it.substringBefore("://") in setOf("s3", "az", "abfs", "abfss", "gs") }
        }

        fun resolve(root: Path): QueryLanceStore? {
            if (type != "lancedb" || lanceUri(root) != null) return null
            val path = QueryEnvironment(root).expand(dbUri ?: "output/lancedb")
            require(!path.contains("://") || path.startsWith("file:")) { "LanceDB queries require a local db_uri." }
            val directory = if (path.startsWith("file:")) Path.of(java.net.URI.create(path)) else root.resolve(path)
            return QueryLanceStore(
                directory.normalize(),
                vectorSchemas(),
            )
        }
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    private data class RawVectorSchema(
        @param:JsonProperty("index_name") val indexName: String? = null,
        @param:JsonProperty("id_field") val idField: String = "id",
        @param:JsonProperty("vector_field") val vectorField: String = "vector",
    )

    @JsonIgnoreProperties(ignoreUnknown = true)
    private data class RawModelConfig(
        val model: String? = null,
        @param:JsonProperty("model_provider") val provider: String = "openai",
        @param:JsonProperty("api_base") val apiBase: String? = null,
        @param:JsonProperty("api_key") val apiKey: String? = null,
        @param:JsonProperty("api_version") val apiVersion: String? = null,
        @param:JsonProperty("azure_deployment_name") val deployment: String? = null,
        @param:JsonProperty("auth_method") val authMethod: String = "api_key",
        @param:JsonProperty("call_args") val callArgs: Map<String, Any?> = emptyMap(),
        val dimensions: Int? = null,
        val temperature: Double? = null,
        @param:JsonProperty("top_p") val topP: Double? = null,
        @param:JsonProperty("max_tokens") val maxTokens: Int? = null,
        @param:JsonProperty("max_completion_tokens") val maxCompletionTokens: Int? = null,
    )

    @JsonIgnoreProperties(ignoreUnknown = true)
    private data class RawBasicSearch(
        val prompt: String? = null,
        @param:JsonAlias("completion_model_id") @param:JsonProperty("chat_model_id") val chatModelId: String? = null,
        @param:JsonProperty("embedding_model_id") val embeddingModelId: String? = null,
        val k: Int? = null,
        @param:JsonProperty("max_context_tokens") val maxContextTokens: Int? = null,
    )

    @JsonIgnoreProperties(ignoreUnknown = true)
    private data class RawLocalSearch(
        val prompt: String? = null,
        @param:JsonAlias("completion_model_id") @param:JsonProperty("chat_model_id") val chatModelId: String? = null,
        @param:JsonProperty("embedding_model_id") val embeddingModelId: String? = null,
        @param:JsonProperty("text_unit_prop") val textUnitProp: Double? = null,
        @param:JsonProperty("community_prop") val communityProp: Double? = null,
        @param:JsonProperty("conversation_history_max_turns") val conversationHistoryMaxTurns: Int? = null,
        @param:JsonProperty("top_k_entities") val topKEntities: Int? = null,
        @param:JsonProperty("top_k_relationships") val topKRelationships: Int? = null,
        @param:JsonProperty("max_context_tokens") val maxContextTokens: Int? = null,
    )

    @JsonIgnoreProperties(ignoreUnknown = true)
    private data class RawGlobalSearch(
        @param:JsonProperty("allow_general_knowledge") val allowGeneralKnowledge: Boolean? = null,
        @param:JsonProperty("map_prompt") val mapPrompt: String? = null,
        @param:JsonProperty("reduce_prompt") val reducePrompt: String? = null,
        @param:JsonProperty("knowledge_prompt") val knowledgePrompt: String? = null,
        @param:JsonAlias("completion_model_id") @param:JsonProperty("chat_model_id") val chatModelId: String? = null,
        @param:JsonProperty("embedding_model_id") val embeddingModelId: String? = null,
        @param:JsonProperty("map_max_length") val mapMaxLength: Int? = null,
        @param:JsonProperty("reduce_max_length") val reduceMaxLength: Int? = null,
        @param:JsonProperty("max_context_tokens") val maxContextTokens: Int? = null,
        @param:JsonProperty("data_max_tokens") val dataMaxTokens: Int? = null,
        @param:JsonProperty("dynamic_search_threshold") val dynamicSearchThreshold: Int? = null,
        @param:JsonProperty("dynamic_search_keep_parent") val dynamicSearchKeepParent: Boolean? = null,
        @param:JsonProperty("dynamic_search_num_repeats") val dynamicSearchNumRepeats: Int? = null,
        @param:JsonProperty("dynamic_search_use_summary") val dynamicSearchUseSummary: Boolean? = null,
        @param:JsonProperty("dynamic_search_max_level") val dynamicSearchMaxLevel: Int? = null,
    )

    @JsonIgnoreProperties(ignoreUnknown = true)
    private data class RawDriftSearch(
        @param:JsonProperty("primer_llm_max_tokens") val primerMaxTokens: Int? = null,
        @param:JsonProperty("reduce_temperature") val reduceTemperature: Double? = null,
        @param:JsonProperty("reduce_max_tokens") val reduceMaxTokens: Int? = null,
        @param:JsonProperty("reduce_max_completion_tokens") val reduceMaxCompletionTokens: Int? = null,
        @param:JsonProperty("primer_folds") val primerFolds: Int? = null,
        @param:JsonProperty("data_max_tokens") val dataMaxTokens: Int? = null,
        val concurrency: Int? = null,
        @param:JsonProperty("drift_k_followups") val primerReportLimit: Int? = null,
        val prompt: String? = null,
        @param:JsonProperty("primer_prompt") val primerPrompt: String? = null,
        @param:JsonProperty("reduce_prompt") val reducePrompt: String? = null,
        @param:JsonAlias("completion_model_id") @param:JsonProperty("chat_model_id") val chatModelId: String? = null,
        @param:JsonProperty("embedding_model_id") val embeddingModelId: String? = null,
        @param:JsonProperty("n_depth") val nDepth: Int? = null,
    )
}
