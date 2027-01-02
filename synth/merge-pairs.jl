;; merge-pairs.jl -- dedup new QA lines against the corpus and append survivors.
;; usage: jolt run merge-pairs.jl <corpus.jsonl> <new.jsonl>...
;; Idempotent: dedups on (ns,fn,usage,param,type); re-running appends nothing new.
(require '[clojure.string :as str])
(require '[cheshire.core :as json])
(let [[corpus & news] *command-line-args*
      seen (atom #{})]
  (doseq [l (str/split-lines (slurp corpus)) :when (not (str/blank? l))]
    (let [d (json/parse-string l true)]
      (swap! seen conj [(str (:ns d)) (str (:fn d)) (str (:usage d)) (str (:param d)) (str (:type d)) (str (:q d))])))
  (let [added (atom 0)]
    (doseq [f news l (str/split-lines (slurp f)) :when (not (str/blank? l))]
      (let [d (json/parse-string l true)
            k [(str (:ns d)) (str (:fn d)) (str (:usage d)) (str (:param d)) (str (:type d)) (str (:q d))]]
        (when-not (@seen k)
          (swap! seen conj k)
          (spit corpus (str l "\n") :append true)
          (swap! added inc))))
    (println "merged" @added "new pairs into" corpus)))
