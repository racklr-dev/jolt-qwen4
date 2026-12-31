(ns jolt.train.config
  "LoRA/QLoRA recipe loading. Recipes live in `configs/*.yaml`. The domain-specific, load-bearing part is the **Tier-2
  Qwen4 target_modules** — the Gated-DeltaNet (GDN) linear-attention trunk
  (in_proj_qkv/z/a/b + out_proj) plus attention plus the shared MoE expert. A generic
  LoRA config that omits the GDN projections leaves all ~30 linear-attention layers
  untrained.

  STATUS: STUB. `load-recipe` does not yet parse YAML (jolt has no bundled YAML reader);
  the intended path is a minimal YAML->map reader or an EDN/JSON mirror of each recipe.
  The Tier-2 module list below is authoritative and mirrors configs/godot4.yaml."
  (:require [clojure.string :as str]
            [clojure.java.io :as io]))

;; Authoritative Tier-2 target modules for Qwen4 (mirrors configs/godot4.yaml).
(def qwen4-tier2-target-modules
  [:in_proj_qkv :in_proj_z :in_proj_a :in_proj_b :out_proj   ; GDN linear-attention trunk
   :q_proj :k_proj :v_proj :o_proj                            ; self-attention
   [:shared_expert.gate_proj] [:shared_expert.up_proj] [:shared_expert.down_proj]]) ; MoE expert

(defn target-modules
  "The Tier-2 target module list for a Qwen4 recipe (or the default Qwen4 set)."
  ([] qwen4-tier2-target-modules)
  ([recipe] (or (:target_modules (or (:lora recipe) {})) qwen4-tier2-target-modules)))

(defn load-recipe
  "Load a recipe (configs/godot4.yaml). STUB: YAML parsing not implemented.
   TODO: minimal YAML->map reader, or keep an EDN/JSON mirror beside each .yaml.
   For now, if given an EDN/JSON path it can be read with clojure.data/json or edn."
  [path]
  (let [f (io/file path)]
    (if-not (.exists f)
      (throw (ex-info "recipe not found" {:path path}))
      (case (last (str/split (str path) #"\."))
        "yaml" (throw (ex-info "YAML recipe parsing not implemented in stub (see config.clj docstring)" {:path path}))
        "edn"  (read-string (slurp f))
        "json" (throw (ex-info "use clojure.data/json for .json recipes" {:path path}))
        (throw (ex-info "unsupported recipe format" {:path path}))))))

(defn- ^String json-escape
  [s] (str/replace (str/replace (str s) "\\" "\\\\") "\"" "\\\""))

(defn- target-name
  "Serialize a target module spec (keyword :q_proj or nested [:shared_expert.gate_proj])
   to its dotted string name for adapter_config.json."
  [t] (name (if (sequential? t) (first t) t)))

(defn adapter-config-json
  "PURE: render a peft LoRA adapter_config.json string from r/alpha/dropout/targets."
  [r alpha dropout targets]
  (str "{\n"
       "  \"peft_type\": \"LORA\",\n"
       "  \"base_model_name_or_path\": \"Qwen/Qwen4-35B-A3B\",\n"
       "  \"r\": " r ",\n"
       "  \"lora_alpha\": " alpha ",\n"
       "  \"lora_dropout\": " dropout ",\n"
       "  \"bias\": \"none\",\n"
       "  \"task_type\": \"CAUSAL_LM\",\n"
       "  \"target_modules\": [" (str/join ", " (map (fn [t] (str "\"" (json-escape (target-name t)) "\"")) targets)) "]\n"
       "}\n"))

(defn write-recipe!
  "Emit the trainer-native peft config (adapter_config.json) for the QLoRA backend
   (godot.qwen4.train / finetune/qlora_finetune.py) from a recipe map. The recipe's
   :lora sub-map (or top-level) supplies r / alpha / dropout / target-modules;
   target-modules defaults to the authoritative Qwen4 Tier-2 set. Returns the path."
  [recipe out-dir]
  (let [d (io/file out-dir)
        _ (.mkdirs d)
        lora (or (:lora recipe) {})
        r (or (:r lora) (:r recipe) 16)
        alpha (or (:alpha lora) (:alpha recipe) 32)
        dropout (or (:dropout lora) (:lora_dropout lora) 0.05)
        targets (or (:target-modules lora) (:target_modules lora) (target-modules recipe))
        f (io/file d "adapter_config.json")]
    (spit f (adapter-config-json r alpha dropout targets))
    (.getAbsolutePath f)))