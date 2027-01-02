# Dataset schema (jolt-qwen4)

One JSONL schema for every domain (per `holon/jolt-finetune.md`). `jolt train` /
the QLoRA backend reads `instruction / input / output` and skips records longer than
the configured context window (`configs/jolt4.yaml :training :max_seq_len`).

```jsonl
{"instruction":"Write a Godot 4 CharacterBody2D jump","input":"","output":"extends CharacterBody2D\n..."}
{"instruction":"Create a Godot 4 state machine for an enemy","input":"","output":"..."}
```

## Provenance (human-created code only)

the origin corpus does **not** synthesize outputs from a larger model (unlike stanford-alpaca).
All code is **human-created**; an LLM is used only to *label* each snippet. Pairs are
`comment:code` in CodeSearchNet style:

1. Scrape GitHub `language:gdscript license:mit` repos.
2. Find the project manifest; detect version.
3. Split each `.gd` into functions.
4. Label each function with a detailed comment (LLM) → the `instruction`.
5. `output` = the human-written function body (in-code comments preserved).

**Only MIT-licensed code is trained on.** (LICENSE note: keep this constraint.)

## Fields

| field         | meaning |
|---------------|---------|
| `instruction` | detailed natural-language description of what the code does (the label) |
| `input`       | optional extra context (often `""`) |
| `output`      | the human-written GDScript response (Godot 4 preferred; tag 3.x if mixed) |

## Sources

- Pre-assembled: `origin_4x_60k` (up to 60k rows) ships in the origin repo
  (`data/origin_4x_60k/data.json`). `data.clj` normalizes it to
  the JSONL schema above.
- Re-scrape: origin `data/generate_unlabeled_dataset.py` + `data/label_dataset.py`
  (need GitHub + OpenAI keys) — see `scripts/` (stub).

## Verification gate (qwen-4-for-3d: data is the hard part)

A few hundred–1k *verified* examples beat 60k raw ones. Before training, run a
verification/dedup pass (headless Godot 4 parse of each `output`); drop unparseable
snippets. Record the pass rate — it is the baseline the eval gate compares against.