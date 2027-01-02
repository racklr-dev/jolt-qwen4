(ns jolt.qa.convert
  "Convert the merged Jolt QA corpus (qa-pairs.jsonl, schema
  {ns fn usage value [?type]}) into the finetune instruction/output schema.

  Fixes over godot.qwen4.finetune.convert-jolt-qa:
   - validates s-expr balance; reports malformed usages instead of emitting
     broken records;
   - filters empty answers WITH A COUNT, not a silent drop;
   - dedups on (ns, fn, usage), keeping the first;
   - accepts either :value (a string result) or :type (inferred type) as the
     answer, preferring :value;
   - emits a natural-language question derived from ns + fn + usage.

  Usage: jolt run -m jolt.qa.convert <qa-pairs.jsonl> <out.jsonl>"
  (:require [clojure.data.json :as json]
            [clojure.string :as str]))

(defn- balanced?
  "True when parens/brackets/braces balance, respecting string literals and
  backslash escapes. Catches the truncated usages in the corpus."
  [^String s]
  (loop [cs (seq s) depth 0 in-str? false esc? false]
    (if-not cs
      (and (zero? depth) (not in-str?))
      (let [c (first cs) r (next cs)]
        (cond
          esc?          (recur r depth in-str? false)
          (= c \\)      (recur r depth in-str? true)
          (= c \")      (recur r depth (not in-str?) false)
          in-str?       (recur r depth in-str? false)
          (or (= c \() (= c \[) (= c \{)) (recur r (inc depth) false false)
          (or (= c \)) (= c \]) (= c \}))
          (if (pos? depth) (recur r (dec depth) false false) false)
          :else         (recur r depth false false))))))

(defn- answer-of [r]
  (or (not-empty (str (:value r)))
      (not-empty (str (:type r)))))

(defn- question-of [r]
  (let [ns (:ns r) u (:usage r) t (:type r)]
    (cond
      t  (str "In namespace " ns ", what does `" u "` return, and what is its type?")
      :else (str "In namespace " ns ", what does the call `" u "` evaluate to?"))))

(defn- normalize-record
  "One raw QA row -> [:ok {:instruction :input :output}] or [:reject reason-kw]."
  [r]
  (let [u   (:usage r)
        ans (answer-of r)
        ns  (str (:ns r))
        fn  (str (:fn r))]
    (cond
      (and (string? (:q r)) (string? (:a r)) (seq (:a r)))
      [:ok {:instruction (str (:q r)) :input "" :output (str (:a r))}]
      (not (string? u))    [:reject :no-usage]
      (not (balanced? u))  [:reject :unbalanced]
      (not (seq ans))      [:reject :empty-answer]
      (not (seq ns))       [:reject :no-ns]
      (not (seq fn))       [:reject :no-fn]
      :else                [:ok {:instruction (question-of r)
                                 :input ""
                                 :output (str ans)}])))

(defn- dedup-key [r] [(:ns r) (:fn r) (:usage r) (:q r)])

(defn convert
  "Pure: rows -> {:records [...] :rejected {reason n} :stats {...}}."
  [rows]
  (let [seen (atom #{}) ok (atom []) bad (atom {})]
    (doseq [r rows]
      (let [k (dedup-key r)
            [tag v] (normalize-record r)]
        (cond
          (contains? @seen k) (swap! bad update :duplicate (fnil inc 0))
          (= tag :reject)     (swap! bad update v          (fnil inc 0))
          :else (do (swap! seen conj k)
                    (swap! ok conj v)))))
    {:records @ok :rejected @bad
     :stats {:in (count rows) :out (count @ok)
             :dropped (reduce + 0 (vals @bad))}}))

(defn- read-rows [path]
  (->> (slurp path) str/split-lines (remove str/blank?) (mapv json/read-json)))

(defn -main [in-path out-path]
  (let [rows (read-rows in-path)
        {:keys [records rejected stats]} (convert rows)]
    (spit out-path
          (str (str/join "\n" (map json/json-str records)) "\n"))
    (println "converted" (:out stats) "/" (:in stats) "rows ->" out-path)
    (println "rejected:" rejected)))
