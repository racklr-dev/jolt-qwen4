# jolt-qwen4 — data enumeration plan (QA synthesis to 100K)

Goal: a balanced, verified, question-rich QA corpus for finetuning Qwen4 on the
jolt ecosystem. Four generators, each aimed at one surface area, all verified
over the jolt nREPL (`~/.nodecode/jolt-nrepl.py`, :7889), all idempotent via
`.qa-state/<key>/<round>.status`, all deduped on write.

## Surface areas and why

| # | Source | Surface unit | QA shape | Verify | Why this surface |
|---|--------|--------------|----------|--------|------------------|
| 1 | `jolt-lang.net/docs/*` + `awesome-jolt/docs/guide` | doc section / heading | question -> prose answer; runnable snippet -> verified call/answer | snippet runs | The question-based surface godot data had and qa-synth lacks; docs are the canonical "how/why". |
| 2 | `awesome-jolt` library list | library | "how do I build X in jolt" -> best-practice snippet | runs clean | Expands past defn-drills into apps + web-dev patterns. |
| 3 | `~/.local/bin/clj-kondo`, `clj-paren-repair` | tool + subcommand | how-to question -> config/command answer | runs | High-value tooling the operator named; verifiable. |
| 4 | every `.clj` under ecosystem roots | `(defn …)` | 8 one-line calls | runs | Keeps API coverage, but capped so it stops dominating. |

## Caps and diversity (what makes it "expansive and varied")

- Per `(ns,fn)`: max 3 rounds (was 200) — kills the low-level re-drill.
- Per source doc / library: max N pairs — no single page dominates.
- Dedup on write (full-line), plus a per-run uniqueness check.
- Prose-only doc pairs skip verification but still dedup + cap.
- Mix ratio across the four generators so the corpus is balanced, not 90% defn.

## Verification gate

A pair is kept only if its snippet exits 0 with no `ERR:` over nREPL (25s
timeout). Failed candidates are retried up to R rounds, then dropped. The pass
rate is recorded as the baseline the eval gate compares against.

## Accretion

Run all four as sharded workers under the flock launcher toward 100K, mixing
sources. Idempotent `.qa-state` means restarts never duplicate.
