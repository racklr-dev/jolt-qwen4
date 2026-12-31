(ns jolt.qa.core
  "Orchestrator for the Jolt QA -> finetune -> eval vertical.

  Pipeline:  synth -> convert -> train -> eval -> export
             (qa-pairs.jsonl) (finetune.jsonl)

  jolt assembles the corpus and drives the trainer; the gradient step runs in
  an external QLoRA backend (jolt.gpu/jolt-rocm are forward-only) OR in the
  jolt-native toy block (jolt.train.finetune)."
  (:require [jolt.qa.convert :as conv]
            [jolt.train.finetune :as fit]
            [jolt.qa.eval :as ev]
            [jolt.train.export :as ex]
            [clojure.pprint :as pp]))

(defn run-convert
  "qa-pairs.jsonl -> {instruction,input,output} JSONL. Returns the stats map."
  [in-path out-path]
  (let [rows (->> (slurp in-path) clojure.string/split-lines
                  (remove clojure.string/blank?) (mapv clojure.data.json/read-json))
        {:keys [records rejected stats]} (conv/convert rows)]
    (spit out-path
          (str (clojure.string/join "\n" (map clojure.data.json/json-str records)) "\n"))
    (println "[convert]" stats "rejected:" rejected)
    stats))

(defn run-train [data-jsonl epochs lr out-dir]
  (fit/-main data-jsonl (str epochs) (str lr) out-dir))

(defn run-eval [metrics] (ev/promote? metrics))

(defn -main [& args]
  (println "jolt-qa -- QA synthesis -> finetune -> eval")
  (let [[stage & rest] args]
    (case stage
      "convert" (apply run-convert rest)
      "train"   (apply run-train rest)
      "eval"    (println (run-eval (read-string (first rest))))
      (println "usage: jolt-qa <convert|train|eval> ..."))))
