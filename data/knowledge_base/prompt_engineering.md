# Prompt Engineering Guidelines

Prompt engineering is the practice of designing inputs that steer a language
model toward accurate, useful outputs. Clear instructions, explicit output
formats, and worked examples all improve reliability.

## Core techniques

Be specific about the task and the desired format. Provide positive and negative
examples when the format is unusual. Ask the model to reason step by step for
complex tasks. Request structured output such as JSON when the result will be
parsed by code. Constrain the model with system prompts that define its role and
its boundaries.

## Reducing hallucination

To reduce hallucination, instruct the model to answer only from supplied context
and to explicitly say "I don't know" when the answer is absent. Lowering the
temperature makes output more deterministic for factual tasks.
