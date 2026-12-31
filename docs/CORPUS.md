# jolt QA corpus

`qa-pairs.jsonl` is the verified question/answer corpus for finetuning on the
jolt ecosystem. One JSON object per line.

## Schema

Usage pairs (the bulk):

    {"ns": "<namespace>", "fn": "<defn>", "usage": "<one-line call>", "value": "<verified output or \"\">"}

Type-inference pairs (from `JOLT_WP_EXPLAIN`):

    {"ns": "<namespace>", "fn": "<defn>", "param": "<arg>", "type": "<inferred type>"}

## Generators

All live in `jolt-qwen4/synth/` and are sharded + idempotent:

- `qa-synth2.jl` — enumerates `(defn …)` surfaces under `src/`, one-shots 8
  distinct one-line calls per def over the halo API, verifies each over the jolt
  nREPL (`~/.nodecode/jolt-nrepl.py`, :7889), appends verified pairs. Workers
  write per-shard files `qa_<source>_<cat>_<sub>_s<shard>_pairs.jsonl` so shards
  never collide; the shard filter modulates by worker count (2), not the budget.
- `qa-types.jl` — runs `JOLT_WP_EXPLAIN=1`, parses `fn -> param -> inferred-type`,
  emits type-aware pairs into `qa_<source>_types_pairs.jsonl`.

## Verification gate

A usage pair is kept only if its snippet exits 0 with no `ERR:` over nREPL
(25s timeout). Failed candidates are retried up to R rounds, then dropped.

## Merge

New shards are deduped on `(ns,fn,usage[,param,type])` against the existing
corpus before appending. Current size: 35,853 lines.
