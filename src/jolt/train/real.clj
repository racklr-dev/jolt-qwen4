(ns jolt.train.real
  "Unified finetune entrypoint — runs the backend named in an EDN config through the single
  backend registry (godot.qwen4.backends.backend). Swap paths by changing :backend in the
  config:

    {:backend :block  :data \"data/gdscript.jsonl\" :epochs 1 :lr 0.1 :out-dir \"runs/...\"}
        jolt-native SGD over the qwen4-shaped block (jolt.autograd.finetune). Cheap; the
        proven path. (godot.qwen4.backends.block)

    {:backend :real   :model-dir \"/path/Qwen4-35B-A3B\" :tensor-filter \"layers.0...\"
                      :steps 100 :lr 1e-4 :out-dir \"runs/real\"}
        gradient steps on the ACTUAL safetensors weights via jolt.gpu.backprop. Heavy;
        header-only shard reads. (jolt.train.backends.real)

  This ns defaults to :real when the config omits :backend (so an existing real-config.edn
  keeps working); set :backend explicitly to swap. The real-weight loading, GPU gradient
  loop, and bf16 export live in jolt.train.backends.real — this is only the CLI.

  Usage: jolt run -m jolt.train.real <config.edn>"
  (:require [clojure.edn :as edn]
            [godot.qwen4.backends.backend :as backend]))

(defn load-config
  "Read an EDN config file into a map."
  [path] (edn/read-string (slurp path)))

(defn -main
  "Run the backend named in the EDN config (default :real). Resumable via the adapter's
   checkpoint. Returns the adapter's result map."
  [& [cfg-path]]
  (let [cfg (load-config cfg-path)
        cfg (assoc cfg :backend (or (:backend cfg) :real))]
    (backend/run-backend! cfg cfg-path)))
