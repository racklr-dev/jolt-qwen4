(ns jolt.train.backends
  "Finetuning backend registry for the Jolt QA model. Backends:

    1. qlora-bridge   -- subprocess to Unsloth / HF-PEFT (4-bit NF4 base + LoRA).
                        This is the real 35B path.
    2. jolt-native    -- toy block SGD via jolt.autograd.finetune. Fast, no GPU.
    3. distilla       -- DOES NOT EXIST. Named stub.

  The gradient step does NOT run in jolt.gpu/jolt-rocm (forward-only). The
  bridge orchestrates an external Python trainer; jolt-native drives a small
  verified autograd loop."
  (:require [clojure.string :as str]
            [clojure.java.io :as io]
            [jolt.train.config :as cfg]
            [jolt.autograd.finetune :as ft]
            [jolt.autograd.block :as block]))

(defn- env-or [k d]
  (let [v (System/getenv k)] (if (and v (not= v "")) v d)))

(defn trainer-script []
  (env-or "JOLT_QA_QLORA_TRAINER" "finetune/qlora_finetune.py"))

(defn base-model []
  (env-or "JOLT_QA_MODEL"
          (str (System/getProperty "user.home") "/models/Qwen4-35B-A3B")))

(defn train-host []
  (env-or "JOLT_QA_TRAIN_HOST" nil))

(def finetune-budget {:peak-gib 36 :kv-offload true :touch-serving false :promote :adapter})

(defn trainer-command [recipe data-jsonl out-dir]
  (let [r (or recipe {})
        lora (or (:lora r) {})]
    (str/join " " ["python3" (trainer-script)
                   "--model"      (or (:model r) (base-model))
                   "--data"       data-jsonl
                   "--out"        out-dir
                   "--device-map" (or (:device-map r) "cpu")
                   "--limit"      (str (or (:limit r) 2000))
                   "--steps"      (str (or (:steps r) 300))
                   "--batch"      (str (or (:batch r) 1))
                   "--grad-accum" (str (or (:grad-accum r) 8))
                   "--max-len"    (str (or (:max-len r) 512))
                   "--lora-r"     (str (or (:r lora) (:lora-r r) 16))])))

(defn run-command
  "Local or ssh. Returns {:log :exit}."
  [cmd]
  (let [host (train-host)
        logf (env-or "JOLT_QA_TRAIN_LOG"
                     (str (System/getProperty "java.io.tmpdir") "/jolt-qa-train.log"))
        redir (str cmd " > " logf " 2>&1")
        full  (if host (str "ssh -o BatchMode=yes " host " '" redir "'") redir)
        p (.start (ProcessBuilder. (into-array String ["bash" "-c" full])))
        exit (.waitFor p)
        log (try (slurp logf) (catch Throwable _ ""))]
    {:log log :exit exit}))

(defn qlora-bridge-backend []
  {:name "qlora-bridge"
   :available? (fn []
                 (let [h (train-host)]
                   (if h
                     (try (zero? (:exit (run-command (str "test -f " (trainer-script)))))
                          (catch Throwable _ false))
                     (.exists (io/file (trainer-script))))))
   :train! (fn [recipe data-jsonl out-dir]
             (let [cmd (trainer-command recipe data-jsonl out-dir)
                   res (run-command cmd)
                   ap  {:config (str out-dir "/adapter_config.json")
                        :weights (str out-dir "/adapter_model.safetensors")}]
               {:adapter (:weights ap)
                :adapter-config (:config ap)
                :metrics {} :exit (:exit res) :command cmd :log (:log res)}))})

(defn jolt-native-backend []
  {:name "jolt-native"
   :available? (fn [] true)
   :train! (fn [recipe _data-jsonl out-dir]
             (let [r (or recipe {})
                   steps (or (:steps r) 300) lr (or (:lr r) 0.1)
                   params (mapv (fn [i] (* 0.2 (Math/sin (+ 1.0 i)))) (range 129))
                   xs (mapv (fn [i] (mapv (fn [c] (* 0.3 (Math/sin (+ 1.0 i c)))) (range 3))) (range 6))
                   ts (mapv (fn [i] (mapv (fn [c] (* 0.3 (Math/sin (+ 2.0 i c)))) (range 3))) (range 6))
                   [_ curve] (ft/finetune block/block-loss block/block-train-backward
                                          params [[xs ts]] steps lr)]
               {:backend "jolt-native" :steps steps :lr lr
                :initial-loss (first curve) :final-loss (last curve)}))})

(defn distilla-backend []
  {:name "distilla"
   :available? (fn [] false)
   :train! (fn [_ _ _] (throw (ex-info "distilla does not exist" {})))})

(defn backends [] [(qlora-bridge-backend) (jolt-native-backend) (distilla-backend)])

(defn select-backend
  ([] (select-backend (System/getenv "JOLT_QA_BACKEND")))
  ([pref]
   (let [bs (backends)]
     (or (first (filter #(= (:name %) (str/lower-case (or pref "qlora-bridge"))) bs))
         (first (filter (fn [b] (try ((:available? b)) (catch Throwable _ false))) bs))
         (first bs)))))

(defn train!
  ([recipe data-jsonl] (train! recipe data-jsonl "runs/jolt-qa"))
  ([recipe data-jsonl out-dir]
   (let [b (select-backend)]
     (println "[train] backend:" (:name b))
     ((:train! b) recipe data-jsonl out-dir))))
