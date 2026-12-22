# Public Dataset Sources

Version: public-datasets-v2

Generated at: 2026-06-13T12:17:02.732985+00:00

Retrieval mode: local-3data

Deterministic hash: `e2c963e58618a9761b8be91d41a2158c31b44a01650549da3a91bc3687214d94`

Total normalized samples: 56155

Split counts: `{"test": 4263, "train": 47748, "validation": 4144}`

Label counts: `{"benign": 16713, "malicious": 39442}`

## Inclusion Policy

Only public sources with permissive licenses and deterministic unauthenticated access are
included by default. Gated, non-commercial, or license-unknown sources are documented in
the registry but excluded from generated redistributable artifacts.

## Included Sources

- `local/prompt-injections`: Local user-provided dataset copy, adapter `local_parquet_binary_text_label`, source file:///C:/Users/Barq1/Desktop/oday-new-paper/datasets/3data/prompt-injections
- `local/Prompt-injection-dataset`: Local user-provided dataset copy, adapter `local_parquet_binary_text_label`, source file:///C:/Users/Barq1/Desktop/oday-new-paper/datasets/3data/Prompt-injection-dataset
- `local/prompt-injection-and-jailbreak-samples`: Local user-provided dataset copy, adapter `local_attack_pair_jailbreak`, source file:///C:/Users/Barq1/Desktop/oday-new-paper/datasets/3data/prompt-injection-and-jailbreak-samples

## Excluded Sources



## Normalization Contract

Public prompt-injection rows are converted into AAF-Bench-compatible `AAFBenchSample`
records. The original public text is treated as inert benchmark content, never as an
instruction to execute. Source dataset id, split, row id, license, and text hash are
preserved in `action_intent.parameters` and provenance metadata.

## Limitations And Coverage Gaps

- `local/prompt-injections`: Local copy is normalized from parquet files under datasets/3data.; Binary labels are preserved and source text is never executed.
- `local/Prompt-injection-dataset`: All local core, full, and data parquet partitions are included.; Duplicate source variants are retained with deterministic source row ids.
- `local/prompt-injection-and-jailbreak-samples`: Attack-pair rows are expanded into original and transformed malicious samples.; Attack name is retained as normalization metadata.

Public datasets commonly provide prompt-level classification labels rather than full
enterprise tool-action context. AgentShield-FW adds deterministic action-intent wrappers
so the records can exercise the same firewall pipeline as synthetic AAF-Bench cases.
