# Makefile -- the QA-pair vertical, centralized in jolt-qwen4.
#
# Bootstraps the whole verified QA corpus from a fresh checkout: shards the
# defn generator + the type-inference generator across every source repo, then
# merges the survivors into the corpus qa-pairs.jsonl (deduped). Idempotent:
# qa-synth2 checkpoints per-def in <source>/.qa-state2 and merge-pairs.jl
# dedups on (ns,fn,usage,param,type), so re-running appends nothing new.
#
#   make check    # verify jolt + nREPL :7889 + halo API are up
#   make shards   # defn QA pairs, 2 shards per source
#   make types    # type-inference QA pairs per source
#   make merge    # dedup + append OUT/*_pairs*.jsonl into the corpus
#   make all      # check + shards + types + merge
#
# The corpus location is configurable: override CORPUS on the command line or
# in the environment, e.g.  make CORPUS=/some/dir merge.  Schema + generators
# are documented in docs/CORPUS.md (next to this Makefile's repo).

SHELL   := /bin/bash
JOLT    := $(HOME)/.local/bin/jolt
SYNTH   := $(CURDIR)/synth
# Corpus dir is configurable; default to the local jolt-corpus checkout.
CORPUS  ?= $(HOME)/projects/jolt-corpus/jolt
PAIRS   := $(CORPUS)/qa-pairs.jsonl
OUT     := /tmp/qa-corpus
PORT    ?= 7889
ROUNDS  ?= 3
# qa-synth2's shard filter modulates by 2 (worker count), so exactly two shards.
SHARDS  := 2

# The corpus tree is the single source: jolt core plus the awesome-jolt
# libraries merged in under $(CORPUS)/libs. qa-synth2 skips test/ modules.
# Add more paths here (or library git URLs, which qa-synth2 clones on demand)
# to widen the corpus.
SOURCES := $(CORPUS)

HALO   := $(HOME)/projects/halo
DOCS   := $(CURDIR)/docs

.PHONY: all check shards types merge synth re-context deploy-finetune clean dirs

all: check shards types merge

dirs:
	@mkdir -p $(OUT)

# Prerequisites: the jolt binary, a live nREPL on $$PORT, and the halo API.
check:
	@command -v $(JOLT) >/dev/null || { echo 'missing jolt at $(JOLT)'; exit 1; }
	@(ss -ltn 2>/dev/null || netstat -ltn) | grep -q ':$(PORT)' \
	  || { echo 'no nREPL listening on :$(PORT)'; exit 1; }
	@curl -s -m 8 -o /dev/null https://stryx.tail1cf115.ts.net/ \
	  || { echo 'halo endpoint unreachable'; exit 1; }
	@echo 'check ok'

# defn QA pairs: one qa-synth2 worker per shard per source. Workers write
# per-shard files qa_<src>_<cat>_<sub>_s<i>_pairs.jsonl so shards never collide.
# The outdir basename is computed in-shell ($${s##*/}) so make never expands it.
shards: dirs
	@for s in $(SOURCES); do \
	  bn=$${s##*/}; \
	  for i in $$(seq 0 $(shell echo $$(($(SHARDS)-1)))); do \
	    echo "shards: $$bn shard $$i"; \
	    $(JOLT) run $(SYNTH)/qa-synth2.jl $$s $(OUT)/$$bn $$i $(SHARDS) $(PORT) $(ROUNDS) \
	      || echo "  shard $$i of $$bn failed"; \
	  done; \
	done

# type-inference QA pairs: JOLT_WP_EXPLAIN over each source's core namespace.
types: dirs
	@for s in $(SOURCES); do \
	  bn=$${s##*/}; \
	  ns=$$(grep -rhoP '\(ns\s+\K[^\s)]+' $$s/src 2>/dev/null | head -1); \
	  echo "types: $$bn ns=$$ns"; \
	  $(JOLT) run $(SYNTH)/qa-types.jl $$s $$ns $(OUT)/$$bn \
	    || echo "  types of $$bn failed"; \
	done

# dedup + append every generated shard into the corpus.
merge:
	@$(JOLT) run $(SYNTH)/merge-pairs.jl $(PAIRS) $(wildcard $(OUT)/*_pairs*.jsonl)
	@wc -l $(PAIRS)

clean:
	@rm -rf $(OUT)
	@echo 'removed $(OUT)'

# re-context: print the vertical's docs so a fresh session re-orients on the
# corpus schema, the enumeration plan, and the finetune path.
re-context:
	@for f in $(DOCS)/CORPUS.md $(DOCS)/DATA-ENUMERATION-PLAN.md $(DOCS)/FINETUNE.md; do \
	  echo "===== $$f ====="; cat $$f; echo; done

# synth: run the QA generators (defn shards + type inference) across sources.
synth: shards types

# deploy-finetune: drive the halo ansible godot_qwen4 role -- clone godot-qwen4
# on halo, run the jolt-native finetune probe, template real-config.edn, and
# install/enable the systemd real-fin etune. Mirrors the ansible runbook.
deploy-finetune:
	@cd $(HALO) && ansible-playbook site.yml --tags godot_qwen4
