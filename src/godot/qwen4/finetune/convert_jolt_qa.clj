(ns godot.qwen4.finetune.convert-jolt-qa
  "Convert a jolt-corpus qa-pairs JSONL ({ns fn usage value}) into the finetune
  schema ({instruction input output}). One record per QA pair with a non-empty
  value; instruction is the call expression, output is its result.

  Usage: jolt run -m godot.qwen4.finetune.convert-jolt-qa <in.jsonl> <out.jsonl>"
  (:require [clojure.data.json :as json]
            [clojure.string :as str]))

(defn -main [in-path out-path]
  (let [rows (->> (slurp in-path)
                  str/split-lines
                  (remove str/blank?)
                  (map json/read-json))
        out (->> rows
                 (filter #(seq (:value %)))
                 (map (fn [r]
                        {:instruction (str "Evaluate: " (:usage r))
                         :input ""
                         :output (:value r)}))
                 (map #(json/write-str %))
                 (str/join "\n"))]
    (spit out-path (str out "\n"))
    (println "converted" (count rows) "rows ->" out-path)))
