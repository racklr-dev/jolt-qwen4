# jolt-qwen4 finetune runbook

How to take a base Qwen4, finetune it on a domain corpus, and get a
specialized model you can run on the halo box. Written for future-us:
every step has a command and an example.

## 0. What lives where
- base weights: /home/stryx/models/Qwen4-35B-A3B (33 safetensors shards, bf16)
- repo: ~/projects/jolt/jolt-qwen4 (jolt, run with ~/.local/bin/jolt)
- corpus: data/<name>.jsonl  (jolt-qa.jsonl is the jolt one)
- runs: runs/<run>/ckpt.json (qlora adapter) or ckpt.edn + *.bin (real)
- jolt gpu stdlib: /home/stryx/jolt-lang-gpu (OpBitcast shim lives here)

## 1. Corpus format (this is the only thing you swap to pivot)
One JSON object per line:
  {"messages": [{"role":"user","content":"..."},
                 {"role":"assistant","content":"..."}]}
For jolt the content is jolt API QA pairs. To finetune on a
NEW datatype, just write a new jsonl in this shape - nothing else changes.
See data/schema.md for the exact schema.

## 2. Finetune (qlora, adapter-only)
  jolt run -m jolt.train.finetune --corpus data/gdscript.jsonl --run runs/full
Produces runs/full/ckpt.json (adapter). Resumable; bump --run to restart.

## 3. Real finetune (merged bf16 tensor)
  jolt run -m jolt.train.real ...
Produces runs/real/finetuned-bf16.bin + ckpt.edn (a single tensor, e.g.
mtp.layers.0.self_attn.q_proj.weight).

## 4. Merge qlora adapter into base (the specialized model)
The qlora ckpt now writes a .layout sidecar (tensor names+shapes), so the
merge is self-describing - nothing to remember:
  (jolt.autograd.finetune/merge-qlora! base-path ckpt out-dir layout)
Streams per-tensor: read shard, W += B@A, write. I/O-bound: ~70GB
read+write, <10GB RAM, a few minutes on NVMe.

## 5. Run it (AR sampler)
  JOLT_MAX_HEAP=off jolt run -m jolt.train.ar <prompt> <tokens>
Uses a disk decode cache (*.f64 next to the shard) so the bf16->fp32
decode is paid once; per-token is a GPU matmul.

## 6. GPU bf16->fp32 (OpBitcast)
jolt.gpu shim: SPIR-V opcode 127 + MSL as_type<float> + native-ast prim
bitcast-f. Kernel decodes bf16 pairs to fp32 on-device (ktest.clj).

## Pivot checklist
1. write data/<new>.jsonl in the messages shape
2. run step 2 (qlora) on it
3. run step 4 merge -> specialized weights
4. run step 5 to generate
