# Evaluation Summary

This file contains compact results from the project's existing 23-case
generation evaluation. It intentionally excludes retrieved document text,
raw model responses, local paths, prompts, and per-case runtime artifacts.

| Generation backend | Final pass rate | Raw generation pass rate | Repair-used rate | Fallback-used rate | Final failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local baseline | 22/23 (95.65%) | 2/23 (8.70%) | 21/23 (91.30%) | 20/23 (86.96%) | 1 |
| SiliconFlow Qwen/Qwen3.6-27B | 23/23 (100%) | 23/23 (100%) | 0/23 (0%) | 0/23 (0%) | 0 |

The raw generation pass rate measures whether the first model response passed
without repair or fallback. The final pass rate measures the system output
after the configured validation, repair, and fallback stages.

These values were copied from the completed local aggregate reports; this
publication cleanup did not rerun generation or contact a model provider.
