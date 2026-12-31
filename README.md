# jolt-qwen4 — finetune Qwen4 on synthesized jolt API QA pairs

> Method reference: McKenna et al., *Synthetic Function Demonstrations Improve
> Generation in Low-Resource Programming Languages* (LREC 2026),
> <https://aclanthology.org/2026.lrec-1.242.pdf>. Like that paper we collate
> library documentation, synthesize demonstrations per function, and finetune a
> student; we add a second vertical (type/param answers from `JOLT_WP_EXPLAIN`)
> and vary the grounding input per function so one function yields many pairs.

**Goal:** accrete a 100K-pair QA corpus by autonomously exploring the jolt
ecosystem — its source, documentation, and common patterns — synthesizing
one-line call/answer pairs, verifying each live over jolt, and finetuning
Qwen4-35B-A3B on the result. Generation, verification,
and the finetune loop are all jolt.

## The corpus

- Root: `~/projects/jolt-corpus/jolt/`
- Pairs: `qa-pairs.jsonl`, one `{"ns","fn","usage","value"}` per line.
- Idempotency: `.qa-state/<ns>/<fn>/<round>.status` — a round is marked `done`
  so restarts never duplicate.
- Shard logs: `qa-shard{0,1,2}.log`.
- Current: **53,606 pairs** (target 100K), 10,115 rounds marked done.

## The generator — `one-shot-bench/qa-synth.jl`

A jolt script; point it at any repo root. Per module:

1. Enumerate every `.clj` under the root (skipping `src/`), sharded by
   `hash(path) mod total`.
2. For each `(defn ...)`, extract name / signature / docstring.
3. One-shot the model (`halo/qwen4` via the halo gateway): "write 8 different
   one-line calls to this fn", up to 200 rounds per def.
4. Verify each candidate usage live over the jolt nREPL
   (`~/.nodecode/jolt-nrepl.py`, port 7889): `(require ns) usage`, 25s timeout,
   exit-0 and no `ERR:`.
5. Append only verified pairs to `qa-pairs.jsonl`; mark the round done.

Model creds come from `~/.nodecode/auth.json` (key) and `~/.nodecode/config.jsonc`
(base URL, or `$HALO_BASE_URL`).

## Launcher — `one-shot-bench/qa-launch.sh`

`qa-launch.sh <root> <filter> <port> <total>` — flock-guarded (`/tmp/qa-synth.lock`),
keeps at most 2 shard workers alive, each `nohup`'d to its own shard log.

## Finetune path

`finetune/convert_jolt_qa.clj` converts `{ns fn usage value}` → the finetune
schema `{instruction input output}` (instruction = the call, output = its
result), keeping non-empty answers → `data/jolt-qa.jsonl`.

```
# convert (already run; output committed)
jolt run -m godot.qwen4.finetune.convert-jolt-qa <qa-pairs.jsonl> data/jolt-qa.jsonl
# train
jolt run -m godot.qwen4.finetune.finetune data/jolt-qa.jsonl <steps> [lr] [out-dir]
```

## Lineage

Fork of `racklr-dev/godot-qwen4` (Godot GDScript finetune); pivoted to the jolt
API QA corpus. The godot side's measured base-vs-ft bench and roadmap remain in
that repo's README.
