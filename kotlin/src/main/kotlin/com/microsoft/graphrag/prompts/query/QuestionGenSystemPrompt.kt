package com.microsoft.graphrag.prompts.query

import com.microsoft.graphrag.query.loadQueryPrompt

/** System prompt template used to generate follow-up questions from context tables. */
val QUESTION_SYSTEM_PROMPT = loadQueryPrompt("question_gen_system_prompt")
