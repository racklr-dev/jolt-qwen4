(ns jolt.qa.corpus
  "Loader + pure transforms for the merged Jolt QA corpus (qa-pairs.jsonl).
  Replaces the godot-dodo 62k GDScript loader."
  (:require [clojure.data.json :as json]
            [clojure.string :as str]))

(defn default-corpus-path []
  (or (System/getenv "JOLT_QA_CORPUS")
      (str (System/getProperty "user.home")
           "/projects/jolt-corpus/jolt/qa-pairs.jsonl")))

(defn load-records
  ([] (load-records (default-corpus-path)))
  ([path]
   (->> (slurp path) str/split-lines (remove str/blank?) (mapv json/read-json))))

(defn stats [records]
  {:n (count records)
   :ns (count (distinct (map :ns records)))
   :fn (count (distinct (map (juxt :ns :fn) records)))
   :nonempty-value (count (filter #(seq (str (:value %))) records))
   :nonempty-type  (count (filter #(seq (str (:type %)))  records))})
