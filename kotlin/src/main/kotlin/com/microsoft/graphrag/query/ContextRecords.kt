package com.microsoft.graphrag.query

import com.microsoft.graphrag.query.LocalSearchContextBuilder.ConversationHistory
import com.microsoft.graphrag.query.LocalSearchContextBuilder.ConversationTurn

/**
 * Produces an immutable representation of context records keyed by string.
 *
 * Each entry's list of mutable maps is converted to a list of immutable maps.
 *
 * @return A map with the same keys where each value is a `List<Map<String, String>>` (immutable maps).
 */
internal fun Map<String, List<MutableMap<String, String>>>.toImmutableContextRecords(): Map<String, List<Map<String, String>>> =
    mapValues { (_, records) -> records.map { it.toMap() } }

/**
 * Converts each context record map in the receiver to a mutable map, preserving outer keys and list order.
 *
 * @return A map with the same keys where each value is a list of mutable copies of the original maps.
 */
internal fun Map<String, List<Map<String, String>>>.toMutableContextRecords(): Map<String, List<MutableMap<String, String>>> =
    mapValues { (_, records) -> records.map { it.toMutableMap() } }

internal fun buildConversationHistorySection(
    conversationHistory: ConversationHistory,
    includeUserOnly: Boolean,
    maxQaTurns: Int,
    recencyBias: Boolean,
    tokenBudget: Int,
    columnDelimiter: String,
    tokenCount: (String) -> Int,
): Pair<String, List<MutableMap<String, String>>> {
    val header = "turn$columnDelimiter${"content"}"
    var qaTurns =
        buildList {
            var currentUser: ConversationTurn? = null
            val buffer = mutableListOf<ConversationTurn>()
            for (turn in conversationHistory.turns) {
                if (turn.role == ConversationTurn.Role.USER) {
                    if (currentUser != null) add(QATurn(user = currentUser, answers = buffer.toList()))
                    currentUser = turn
                    buffer.clear()
                } else {
                    buffer += turn
                }
            }
            if (currentUser != null) add(QATurn(user = currentUser, answers = buffer.toList()))
        }
    if (includeUserOnly) {
        qaTurns = qaTurns.map { QATurn(user = it.user, answers = emptyList()) }
    }
    if (recencyBias) qaTurns = qaTurns.asReversed()
    if (maxQaTurns > 0 && qaTurns.size > maxQaTurns) qaTurns = qaTurns.take(maxQaTurns)

    var text = ""
    val rows = mutableListOf<MutableMap<String, String>>()
    for (turn in qaTurns) {
        val candidate = mutableListOf(mutableMapOf("turn" to "user", "content" to turn.user.content))
        if (turn.answers.isNotEmpty()) {
            candidate += mutableMapOf("turn" to "assistant", "content" to turn.answers.joinToString("\n") { it.content })
        }
        val table =
            (rows + candidate).joinToString("\n") { row ->
                listOf(row.getValue("turn"), row.getValue("content"))
                    .joinToString(columnDelimiter) { escapeContextCell(it, columnDelimiter) }
            }
        val section = "-----Conversation History-----\n$header\n$table\n"
        if (tokenCount(section) > tokenBudget) break
        rows += candidate
        text = section
    }
    return text to rows
}

private data class QATurn(
    val user: ConversationTurn,
    val answers: List<ConversationTurn>,
)
