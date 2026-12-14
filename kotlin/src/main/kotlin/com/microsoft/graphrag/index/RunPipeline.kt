package com.microsoft.graphrag.index

import com.microsoft.graphrag.logger.Progress
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.nio.file.Files
import java.nio.file.Path
import java.time.Instant

/**
 * Execute a Pipeline and emit per-workflow run results as a Flow.
 *
 * An update reads the current snapshot and publishes a merged generation only after every workflow succeeds.
 * The previous generation remains available to queries already reading it.
 *
 * @param callbacks Callback interface used for progress and workflow lifecycle notifications.
 * @param isUpdateRun If true, run in update mode (merge new documents with the previous snapshot); otherwise
 * perform a regular run.
 * @param additionalContext Optional map merged into the pipeline run state under the key `"additional_context"`.
 * @param inputDocumentsJson Optional JSON array of preloaded DocumentChunk records.
 * @return A Flow that emits a PipelineRunResult for each executed workflow. On error the Flow emits a single
 * PipelineRunResult describing the failure (workflow name, current state, and error message).
 */
@Suppress("LongParameterList", "LongMethod", "TooGenericExceptionCaught")
suspend fun runPipeline(
    pipeline: Pipeline,
    config: GraphRagConfig,
    callbacks: WorkflowCallbacks,
    isUpdateRun: Boolean = false,
    additionalContext: Map<String, Any?>? = null,
    inputDocumentsJson: String? = null,
): Flow<PipelineRunResult> =
    flow {
        openIndexLock(config.outputDir).use { channel ->
            val lock = channel.tryLock() ?: error("Another indexing run is writing to ${config.outputDir}.")
            lock.use {
                val active = activeIndexDirectory(config.outputDir)
                val previous = if (isUpdateRun) loadExistingState(FilePipelineStorage(active)) else null
                require(previous == null || "text_units" in previous) {
                    "Incremental updates require a Kotlin index with context.json. Build the index first."
                }
                val preloaded = inputDocumentsJson?.let { Json.decodeFromString<List<DocumentChunk>>(it) }
                val stage =
                    if (isUpdateRun || active != config.outputDir) createIndexGeneration(config.outputDir) else config.outputDir
                val context =
                    PipelineRunContext(
                        inputStorage = FilePipelineStorage(config.inputDir),
                        outputStorage = FilePipelineStorage(stage),
                        cache = NoopCache(),
                        callbacks = callbacks,
                        state = mutableMapOf(),
                        previousState = previous,
                        previousStorage = previous?.let { FilePipelineStorage(active) },
                        preloadedChunks = preloaded,
                    )
                if (additionalContext != null) context.state["additional_context"] = additionalContext.toMutableMap()
                if (isUpdateRun) context.state["update_timestamp"] = timestamp()

                var lastWorkflow = "<startup>"
                val start = System.nanoTime()
                var published = false
                var notifyingCollector = false

                suspend fun report(result: PipelineRunResult) {
                    notifyingCollector = true
                    emit(result)
                    notifyingCollector = false
                }

                try {
                    val workflows = pipeline.run().toList()
                    var stopped = false
                    for ((idx, pair) in workflows.withIndex()) {
                        val (name, fn) = pair
                        callbacks.progress(Progress("pipeline ", workflows.size, idx))
                        lastWorkflow = name
                        callbacks.workflowStart(name)
                        val stepStart = System.nanoTime()
                        val result = fn(config, context)
                        callbacks.workflowEnd(name, result)
                        context.stats.workflows[name] = mapOf("overall" to secondsSince(stepStart))
                        report(PipelineRunResult(name, result.result, context.state, null))
                        if (result.stop) {
                            stopped = true
                            break
                        }
                    }
                    if (!stopped) {
                        lastWorkflow = "publish_index"
                        context.stats.totalRuntime = secondsSince(start)
                        dumpJson(context)
                        context.outputStorage.set("last_run.txt", "completed at ${Instant.now()}")
                        callbacks.progress(Progress("pipeline ", workflows.size, workflows.size))
                        if (stage != config.outputDir) {
                            publishIndex(config.outputDir, stage)
                            published = true
                            report(PipelineRunResult(lastWorkflow, stage.toString(), context.state, null))
                        }
                    }
                } catch (error: Exception) {
                    if (notifyingCollector || error is CancellationException) throw error
                    emit(PipelineRunResult(lastWorkflow, null, context.state, listOf(error.message ?: error.javaClass.simpleName)))
                } finally {
                    if (!published && stage != config.outputDir) stage.toFile().deleteRecursively()
                }
            }
        }
    }

private val prettyJson = Json { prettyPrint = true }

/**
 * Load the persisted pipeline run state from `context.json` in the given storage.
 *
 * If `context.json` is not present, returns an empty map. When present, decodes the JSON
 * using StateCodec and returns the resulting state map.
 *
 * @param storage The storage to read `context.json` from.
 * @return A map of state keys to values, or an empty map if no persisted state exists.
 */
private suspend fun loadExistingState(storage: PipelineStorage): Map<String, Any?> {
    val stateJson = storage.get("context.json") ?: return emptyMap()
    val elementMap: Map<String, kotlinx.serialization.json.JsonElement> = Json.decodeFromString(StateCodec.stateSerializer, stateJson)
    return StateCodec.decodeState(elementMap).toMutableMap()
}

/**
 * Persists the current run statistics and state to the configured output storage.
 *
 * Writes a pretty-printed `stats.json` derived from `context.stats`, and writes a pretty-printed
 * `context.json` representing `context.state`. The `"additional_context"` entry is temporarily
 * removed from `context.state` before writing `context.json` and restored afterward so it is not
 * persisted.
 *
 * @param context PipelineRunContext whose `stats` and `state` will be serialized to the output storage.
 */
private suspend fun dumpJson(context: PipelineRunContext) {
    val statsSnapshot = StatsSnapshot(context.stats.workflows, context.stats.totalRuntime)
    val statsJson = prettyJson.encodeToString(statsSnapshot)
    context.outputStorage.set("stats.json", statsJson)

    val temp = context.state.remove("additional_context")
    try {
        val stateJson = prettyJson.encodeToString(StateCodec.stateSerializer, StateCodec.encodeState(context.state))
        context.outputStorage.set("context.json", stateJson)
    } finally {
        if (temp != null) {
            context.state["additional_context"] = temp
        }
    }
}

private fun secondsSince(startNano: Long): Double = (System.nanoTime() - startNano) / 1e9

private fun timestamp(): String =
    java.time.format.DateTimeFormatter
        .ofPattern("yyyyMMdd-HHmmss-SSSSSSSSS")
        .format(java.time.LocalDateTime.now())

@kotlinx.serialization.Serializable
private data class StatsSnapshot(
    val workflows: Map<String, Map<String, Double>>,
    val totalRuntime: Double,
)
