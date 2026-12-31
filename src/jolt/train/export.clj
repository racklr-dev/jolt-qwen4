(ns jolt.train.export
  "Export the finetuned adapter for Godot 4.

  Path: merge LoRA adapter into the base -> GGUF (llama.cpp quant) -> consume via either
    (a) a Godot 4 llama.cpp plugin / GDScript extension (godot-QwenDo style), or
    (b) the halo llama-server (OpenAI-compatible) that Godot queries over HTTP.

  godot-dodo ships model weights + an inference notebook; qwen-4-for-3d publishes
  adapters on HF. This ns is the jolt-side orchestration of merge->convert->serve.

  STATUS: STUB. Merge/convert/serve wiring is TODO. Note the base must be a finetunable
  precision that was actually trained on (not UD-IQ2_XS inference-only)."
  (:require [clojure.java.io :as io]))

(defn merge-adapter
  "Merge a LoRA adapter into the base model -> fused weights. STUB: TODO
   (llama.cpp mergelora / HF merge_and_unload)."
  [base adapter out]
  (throw (ex-info "stub: export/merge-adapter not implemented" {:base base :adapter adapter})))

(defn ->gguf
  "Convert/quantize fused weights -> GGUF for llama.cpp / Godot. STUB: TODO
   (llama.cpp convert + quantize)."
  [fused out quant]
  (throw (ex-info "stub: export/->gguf not implemented" {:out out})))

(defn serve
  "Serve the exported model (halo llama-server, OpenAI-compatible) for Godot to query.
   STUB: TODO — mirror halo/scripts/serve-qwen4.sh for the finetuned GGUF."
  [gguf & {:keys [port ctx] :or {port 8080 ctx 131072}}]
  (throw (ex-info "stub: export/serve not implemented" {:gguf gguf :port port})))