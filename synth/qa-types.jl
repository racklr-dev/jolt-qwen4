;; qa-types.jl -- type-inference vertical: run JOLT_WP_EXPLAIN over a project,
;; parse fn->param->inferred-type, emit type-aware QA pairs into a named capped
;; file (qa_<source>_types_pairs.jsonl, rolls to .2 when >1MB).
;; usage: jolt run qa-types.jl <repo> <entry-ns> <outdir>
(require '[clojure.string :as str])
(require '[cheshire.core :as json])
(def cap-bytes 1048576)
(let [[repo entry outdir] *command-line-args*
      source (last (str/split repo #"/"))
      cmd (str "cd " repo " && JOLT_WP_EXPLAIN=1 JOLT_SKIP_MIN_VERSION=1 jolt build -m " entry " 2>&1")
      pb (ProcessBuilder. ["sh" "-c" cmd])
      p (.start pb)
      sb (StringBuilder.) b (byte-array 8192) in (.getInputStream p)]
  (loop [] (let [n (.read in b)] (when (pos? n) (.append sb (String. b 0 n)) (recur))))
  (.waitFor p)
  (let [lines (str/split-lines (.toString sb))
        out (str outdir "/qa_" source "_types_pairs.jsonl")
        cur-fn (atom nil) cur-ns (atom nil) n (atom 1)]
    (doseq [l lines]
      (when-let [fh (re-find #"^  fn (\S+)" l)]
        (let [parts (str/split (nth fh 1) #"/")]
          (reset! cur-ns (first parts)) (reset! cur-fn (second parts))))
      (when-let [m (re-find #"^    param ([^:]+): (.+)$" l)]
        (let [p (str/trim (nth m 1)) t (str/trim (nth m 2))]
          (when (not= t "untyped")
            (let [f (if (> @n 1) (str outdir "/qa_" source "_types_pairs." @n ".jsonl") out)]
              (spit f (str (json/generate-string {:ns @cur-ns :fn @cur-fn :param p :type t}) "\n") :append true)
              (when (> (.length (java.io.File. f)) cap-bytes) (swap! n inc))
              (println "type-pair" @cur-ns @cur-fn p t))))))))
