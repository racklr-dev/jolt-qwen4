;; qa-synth4.jl -- corrected QA generator (supersedes qa-synth2/qa-synth3).
;;
;; Emits one JSON record per line:
;;   {ns,fn,qualified,q,usage,value,value_type,type,signature}
;; Fixes over synth3: string-aware balanced?; string-key JSON access for demo
;; lines; per-round checkpointing; per-fn cap resumed from existing shards.
;; usage: jolt run qa-synth4.jl <source> <outdir> [shard] [total] [port] [rounds]
(require '[clojure.string :as str])
(require '[cheshire.core :as json])
(def home (System/getProperty "user.home"))
(def auth (json/parse-string (slurp (str home "/.nodecode/auth.json")) true))
(def gkey (get-in auth [:api_keys :halo :key]))
(def cfgtxt (slurp (str home "/.nodecode/config.jsonc")))
(def gurl (or (when-let [e (System/getenv "HALO_BASE_URL")] (str e "/chat/completions"))
              (str (or (when-let [i (str/index-of cfgtxt "\"base_url\"")] (subs cfgtxt (+ i 12) (str/index-of cfgtxt "\"" (+ i 12)))) "http://localhost:8080") "/chat/completions")))
(def cap-bytes 1048576)
(def max-per-fn 6)
(def groundings ["a jolt REPL session driving the stdlib" "a jolt CLI tool parsing argv"
                 "jolt.ffi calls into a C library" "a jolt nREPL client talking to a server"
                 "a jolt microvm / libkrun setup" "a jolt web service handling JSON"
                 "a jolt game loop with raylib-jlt" "a jolt data pipeline over collections"])

(defn resolve-src [s]
  (if (re-find #"^(https?://|git@)" s)
    (let [name (last (str/split (str/trim s) #"/"))
          dir (str home "/.cache/qa-src/" (str/replace name #"\.git$" ""))]
      (when-not (.exists (java.io.File. dir))
        (-> (.start (ProcessBuilder. ["git" "clone" "--depth" "1" s dir])) .waitFor))
      dir)
    s))

(defn nrepl [code port]
  (let [pb (ProcessBuilder. ["python3" (str home "/.nodecode/jolt-nrepl.py") (str port) code])
        p (.start pb) sb (StringBuilder.) b (byte-array 8192) in (.getInputStream p)]
    (loop [] (let [n (.read in b)] (when (pos? n) (.append sb (String. b 0 n)) (recur))))
    (.waitFor p)
    (let [s (.toString sb)] {:out s :val (or (second (re-find #"(?m)^VALUE: (.*)$" s)) "") :code (.exitValue p)})))

(defn timeout-call [f ms]
  (let [r (atom :pending) t (Thread. (fn [] (reset! r (f))))]
    (.start t) (.join t ms) @r))

(defn extract [path]
  (let [lines (str/split-lines (slurp path))]
    (loop [ls lines acc []]
      (if (empty? ls) acc
          (let [l (str/trim (first ls))]
            (if (str/starts-with? l "(defn ")
              (let [toks (str/split l #"\s+") name (nth toks 1)
                    sig (str/join " " (take-while #(not (str/starts-with? % "\"")) (next toks)))
                    doc (when (str/starts-with? (str/trim (second ls)) "\"") (str/trim (second ls)))]
                (recur (next ls) (conj acc {:name name :sig sig :doc doc})))
              (recur (next ls) acc)))))))

(defn ns-of [p] (when-let [m (re-find #"\(ns\s+([^\s)]+)" (slurp p))] (second m)))
(defn modules [root]
  (->> (file-seq (java.io.File. root))
       (filter #(.isFile %)) (filter #(str/ends-with? (.getName %) ".clj"))
       (filter #(not (re-find #"(^|/)test/" (.getPath %))))))
(defn done? [st k] (.exists (java.io.File. st (str k ".status"))))
(defn mark! [st k] (let [f (java.io.File. st (str k ".status"))] (.mkdirs (.getParentFile f)) (spit f "done")))

;; string/escape-aware balance over parens, brackets, braces.
(defn balanced? [^String s]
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

(defn valid-question? [q] (and (string? q) (str/ends-with? (str/trim q) "?")))
(defn starts-with-qualified? [u qualified] (str/starts-with? u (str "(" qualified " ")))
(defn double-fn? [u qualified] (str/starts-with? u (str "(" qualified " " (second (str/split qualified #"/")) " ")))
(defn trivial-converter? [name u] (and (= name "kw->sym") (re-find #"^\(kw->sym :[a-z-]+\)$" u)))

(defn out-file [outdir source cat sub shard n]
  (let [base (str outdir "/qa_" source "_" cat "_" sub "_s" shard "_pairs")]
    (.mkdirs (java.io.File. outdir))
    (loop [i n]
      (let [f (str base (when (> i 1) (str "." i)) ".jsonl")]
        (if (and (.exists (java.io.File. f)) (> (.length (java.io.File. f)) cap-bytes))
          (recur (inc i)) f)))))

(defn load-existing-counts [outdir source]
  (let [dir (java.io.File. outdir)
        files (when (.exists dir)
                (->> (.listFiles dir)
                     (filter #(str/includes? (.getName %) (str "qa_" source "_")))
                     (filter #(str/includes? (.getName %) "_pairs"))
                     (filter #(str/ends-with? (.getName %) ".jsonl"))))]
    (reduce (fn [a f]
              (reduce (fn [a2 l]
                        (if-let [d (try (json/parse-string l) (catch Exception _ nil))]
                          (if (map? d) (update a2 (str (get d "ns") "/" (get d "fn")) (fnil inc 0)) a2)
                          a2))
                      a (str/split-lines (slurp f))))
            {} (or files []))))

(defn curl-post-retry [gurl gkey body]
  (let [pb (ProcessBuilder. ["curl" "-s" "-m" "60" gurl "-H" "content-type: application/json"
                             "-H" (str "authorization: Bearer " gkey) "--data" "@-"])
        p (.start pb)]
    (dorun (map #(.write (.getOutputStream p) %) [(.getBytes body "UTF-8")]))
    (.close (.getOutputStream p))
    (let [sb (StringBuilder.) b (byte-array 8192) in (.getInputStream p)]
      (loop [] (let [n (.read in b)] (when (pos? n) (.append sb (String. b 0 n)) (recur))))
      (.toString sb))))

(defn llm-content [raw]
  (when-let [j (try (json/parse-string raw true) (catch Exception _ nil))]
    (get-in j [:choices 0 :message :content])))

(let [[src outdir shard total port rounds] *command-line-args*
      shard (or shard "0") total (or total "1") port (or port "7889") rounds (or rounds "3")
      root (resolve-src src)
      source (last (str/split root #"/"))
      st (str root "/.qa-state4")
      seen (atom #{})
      perfn (atom (load-existing-counts outdir source))
      shard-n (parse-long shard) total-n (parse-long total) rounds-n (parse-long rounds)]
  (println "qa-synth4: source=" source "shard=" shard-n "/" total-n
           "rounds=" rounds-n "existing-fns=" (count @perfn))
  (doseq [m (modules root)
          :let [ns (ns-of m)]
          :when ns
          :when (= shard-n (mod (Math/abs (hash (.getPath m))) total-n))]
    (let [parts (str/split ns #"\.")
          cat (first parts)
          sub (or (second parts) "core")]
      (doseq [e (extract m) :when (:name e)]
        (let [qualified (str ns "/" (:name e))
              def-key qualified]
          (dotimes [r rounds-n]
            (when-not (done? st (str ns "/" (:name e) "/" r))
              (let [prompt (str "For the jolt function " qualified " with signature " (:sig e)
                                ", write 6 Q&A demonstrations. One JSON object per line, no fences: "
                                "{\"q\":\"How do I ... ?\",\"usage\":\"(" qualified " ...)\"}. "
                                "Rules: (1) usage fully qualified; (2) syntactically balanced; "
                                "(3) question ends with '?'; (4) do not repeat the fn name as first arg; "
                                "(5) ground arguments in: " (nth groundings (mod r (count groundings))) ". "
                                (when (:doc e) (str "Doc: " (:doc e) ". ")))
                    body (json/generate-string {:model "halo/qwen4" :max_tokens 900
                                                :messages [{:role "user" :content prompt}]})
                    raw (curl-post-retry gurl gkey body)
                    content (or (llm-content raw) "")
                    demos (->> (str/split-lines content)
                               (map str/trim) (remove str/blank?)
                               (remove #(str/starts-with? % "```"))
                               (remove #(not (str/starts-with? % "{"))))]
                (doseq [d demos :when (not (@seen d))]
                  (when-let [o (try (json/parse-string d) (catch Exception _ nil))]
                    (when (map? o)
                      (let [q (get o "q") u (get o "usage")]
                        (when (and (valid-question? q) (string? u) (balanced? u)
                                   (starts-with-qualified? u qualified)
                                   (not (double-fn? u qualified))
                                   (not (trivial-converter? (:name e) u))
                                   (< (get @perfn def-key 0) max-per-fn))
                          (let [vf (fn [] (nrepl (str "(require (quote " ns ")) " u) port))
                                tf (fn [] (nrepl (str "(require (quote " ns ")) (type " u) port))
                                v (timeout-call vf 25000)
                                t (timeout-call tf 25000)
                                vtype (if (and (map? t) (= 0 (:code t)) (not (str/includes? (str (:out t)) "ERR:"))
                                               (not (str/blank? (:val t))))
                                        (:val t) "")
                                dedup-k [ns (:name e) u]]
                            (when (and (map? v) (= 0 (:code v))
                                       (not (str/includes? (str (:out v)) "ERR:"))
                                       (not (contains? @seen dedup-k)))
                              (let [rec (json/generate-string
                                         {:ns ns :fn (:name e) :qualified qualified
                                          :q q :usage u :value (:val v)
                                          :value_type vtype :type vtype :signature (:sig e)})
                                    f (out-file outdir source cat sub shard 1)
                                    n (get @perfn def-key 0)]
                                (spit f (str rec "\n") :append true)
                                (swap! perfn assoc def-key (inc n))
                                (swap! seen conj dedup-k)
                                (swap! seen conj d)
                                (println "emit" qualified "->" u))))))))))
              (mark! st (str ns "/" (:name e) "/" r))))))))
  (println "qa-synth4: done. perfn=" (count @perfn) "records=" (count @seen)))
