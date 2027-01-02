# Makefile -- the Jolt QA-pair vertical.
#
#   make check    # verify jolt + nREPL :7889 are up
#   make synth    # shards + types + merge: generate the QA corpus
#   make shards   # defn QA pairs, SHARDS per source (qa-synth4.jl)
#   make types    # type-inference QA pairs per source (ALL namespaces)
#   make merge    # dedup + append OUT/**/*_pairs*.jsonl -> $(PAIRS)
#   make convert  # $(PAIRS) -> data/jolt-qa.jsonl (finetune schema)
#   make all      # check + shards + types + merge + convert
#   make fix F    # cljfmt one file: make fix src/foo/bar.clj

SHELL   := /bin/bash
# corpus pins jolt.autograd 0.8.37; installed jolt is older — run anyway.
export JOLT_SKIP_MIN_VERSION := 1
JOLT    := $(HOME)/.local/bin/jolt
SYNTH   := $(CURDIR)/synth
CORPUS  ?= $(HOME)/projects/jolt-corpus/jolt
PAIRS   := $(CORPUS)/qa-pairs.jsonl
OUT     := /tmp/qa-corpus
FINETUNE ?= $(CURDIR)/data/jolt-qa.jsonl
PORT    ?= 7889
ROUNDS  ?= 3
SHARDS  ?= 2
# Corpus goal: 500K verified QA pairs (100K was the old target; superseded).
TARGET  ?= 500000
SOURCES ?= $(CORPUS) $(wildcard $(CORPUS)/../libs/jlt-commons_*) $(wildcard $(CORPUS)/../libs/glimmer*)
DOCS    := $(CURDIR)/docs

.PHONY: all re-context check dirs shards types docs libs tooling merge convert clean fix synth

# re-context: print the vertical's docs so a fresh session re-orients on the
# corpus schema, the enumeration plan, and the finetune path.
re-context:
	@for f in $(DOCS)/CORPUS.md $(DOCS)/DATA-ENUMERATION-PLAN.md $(DOCS)/FINETUNE.md; do \
	  echo "===== $$f ====="; cat $$f; echo; done

all: check shards types merge convert

# synth: generate the QA corpus — defn pairs + type pairs, then merge.
synth: check shards types docs libs tooling merge

dirs:
	@mkdir -p $(OUT) $(dir $(FINETUNE))

check:
	@command -v $(JOLT) >/dev/null || { echo 'missing jolt at $(JOLT)'; exit 1; }
	@(ss -ltn 2>/dev/null || netstat -ltn) | grep -q ':$(PORT)' || { echo 'no nREPL on :$(PORT)'; exit 1; }
	@echo 'check ok'

shards: dirs
	@for s in $(SOURCES); do \
	  bn=$${s##*/}; \
	  for i in $$(seq 0 $$(($(SHARDS)-1))); do \
	    echo "shards: $$bn shard $$i"; \
	    $(JOLT) run $(SYNTH)/qa-synth4.jl $$s $(OUT)/$$bn $$i $(SHARDS) $(PORT) $(ROUNDS) \
	      || echo "  shard $$i of $$bn failed"; \
	  done; \
	done

# type-inference: enumerate EVERY ns under src/, not just the first.
types: dirs
	@for s in $(SOURCES); do \
	  bn=$${s##*/}; \
	  nses=$$(grep -rhoP '\(ns\s+\K[^\s)]+' $$s/src 2>/dev/null | sort -u); \
	  for ns in $$nses; do \
	    echo "types: $$bn ns=$$ns"; \
	    $(JOLT) run $(SYNTH)/qa-types.jl $$s $$ns $(OUT)/$$bn \
	      || echo "  types of $$bn/$$ns failed"; \
	  done; \
	done

# docs vertical: question -> prose answer per markdown section.
docs: dirs
	@for s in $(SOURCES); do \
	  bn=$${s##*/}; \
	  echo "docs: $$bn"; \
	  $(JOLT) run $(SYNTH)/qa-docs.jl $$s $(OUT)/$$bn $(ROUNDS) \
	    || echo "  docs of $$bn failed"; \
	done

# library vertical: how-do-I-build-X per library in the awesome-jolt list.
libs: dirs
	@list=$(CORPUS)/../awesome-jolt-libraries.txt; \
	[ -f $$list ] || list=$(CORPUS)/awesome-jolt-libraries.txt; \
	echo "libs: $$list"; \
	$(JOLT) run $(SYNTH)/qa-libs.jl $$list $(OUT)/libs $(ROUNDS) \
	  || echo '  libs failed'

# tooling vertical: clj-kondo / clj-paren-repair how-to pairs, verified by run.
tooling: dirs
	@for t in clj-kondo clj-paren-repair; do \
	  echo "tooling: $$t"; \
	  $(JOLT) run $(SYNTH)/qa-tooling.jl $(HOME)/.local/bin/$$t $$t $(OUT)/tooling $(ROUNDS) \
	    || echo "  tooling $$t failed"; \
	done

# recurse: shards land in $(OUT)/$(bn)/qa_*_pairs*.jsonl, so wildcard is wrong.
merge:
	@files=$$(find $(OUT) -type f -name '*_pairs*.jsonl' | sort); \
	if [ -z "$$files" ]; then echo 'no shard files under $(OUT)'; exit 1; fi; \
	$(JOLT) run $(SYNTH)/merge-pairs.jl $(PAIRS) $$files
	@wc -l $(PAIRS)

# QA-pair schema -> finetune schema.
convert:
	@$(JOLT) run -m jolt.qa.convert $(PAIRS) $(FINETUNE)
	@wc -l $(FINETUNE)

clean:
	@rm -rf $(OUT)
	@echo 'removed $(OUT)'

# fix: run cljfmt in place on one file — make fix src/foo/bar.clj
fix: $(filter-out fix,$(MAKECMDGOALS))
	@set -- $(MAKECMDGOALS); f=$$2; \
	  [ -n "$$f" ] || { echo 'usage: make fix <filepath>'; exit 1; }; \
	  cljfmt fix "$$f"

# swallow the filepath 'target' so make never reports No such file for it
%:
	@:
