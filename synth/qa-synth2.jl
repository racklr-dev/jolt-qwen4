;; qa-synth2.jl -- full sharded QA generator. Loads a git repo URL or local dir,
;; enumerates (defn) surfaces (capped), one-shots N calls per def, verifies each
;; over jolt nREPL, appends verified pairs idempotently + deduped.
;; Output files named qa_<source>_<category>_<sub>_pairs.jsonl, capped at 1MB
;; (rolls to .2/.3 when exceeded).
;; usage: jolt run qa-synth2.jl <source> <outdir> [shard] [total] [port] [rounds]
(require '[clojure.string :as str])
(require '[cheshire.core :as json])
(def home (System/getProperty "user.home"))
(def auth (json/parse-string (slurp (str home "/.nodecode/auth.json")) true))
(def gkey (get-in auth [:api_keys :halo :key]))
(def cfgtxt (slurp (str home "/.nodecode/config.jsonc")))
(def gurl (or (System/getenv "HALO_BASE_URL")
              (str (second (re-find #"\"halo\"\s*:\s*\{[^}]*?\"base_url\"\s*:\s*\"([^\"]+)\"" cfgtxt)) "/chat/completions")))
(def cap-bytes 1048576)
;; Grounding contexts, per McKenna et al. (LREC2026): sample a DIFFERENT context
;; per round so one function yields many varied demonstrations. These are jolt
;; domains, not generic tables -- the task is jolt-on-qwen4.
(def groundings ["a jolt REPL session driving the stdlib" "a jolt CLI tool parsing argv" "jolt.ffi calls into a C library" "a jolt nREPL client talking to a server" "a jolt microvm / libkrun setup" "a jolt web service handling JSON" "a jolt game loop with raylib-jlt" "a jolt data pipeline over collections"])

(defn resolve-src [s]
  (if (re-find #"^(https?://|git@)" s)
    (let [name (last (str/split (str/trim s) #"/"))
          dir (str home "/.cache/qa-src/" (str/replace name #"\.git$" ""))]
      (when-not (.exists (java.io.File. dir))
        (-> (.start (ProcessBuilder. ["git" "clone" "--depth" "1" s dir])) .waitFor))
      dir)
    s))

(defn verify [ns usage]
  (let [code (format "(require (quote %s)) %s" ns usage)
        pb (ProcessBuilder. ["python3" (str home "/.nodecode/jolt-nrepl.py") "7889" code])
        p (.start pb) sb (StringBuilder.) b (byte-array 8192) in (.getInputStream p)]
    (loop [] (let [n (.read in b)] (when (pos? n) (.append sb (String. b 0 n)) (recur))))
    (.waitFor p) (let [s (.toString sb) v (or (second (re-find #"(?m)^VALUE: (.*)$" s)) "")] {:out s :val v :code (.exitValue p)})))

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

;; named, 1MB-capped writer: rolls to .2/.3 when a file exceeds cap.
(defn out-file [outdir source cat sub shard n]
  (let [base (str outdir "/qa_" source "_" cat "_" sub "_s" shard "_pairs")]
    (.mkdirs (java.io.File. outdir))
    (loop [i n]
      (let [f (str base (when (> i 1) (str "." i)) ".jsonl")]
        (if (and (.exists (java.io.File. f)) (> (.length (java.io.File. f)) cap-bytes))
          (recur (inc i)) f)))))

(let [[src outdir shard total port rounds] *command-line-args*
      shard (or shard "0") total (or total "1") port (or port "7889") rounds (or rounds "3")
      root (resolve-src src)
      source (last (str/split root #"/"))
      st (str root "/.qa-state2")
      seen (atom #{})
      counters (atom {})]
  (when-let [ex (and (.exists (java.io.File. outdir)) nil)] nil)
  (doseq [m (modules root)
          :let [ns (ns-of m)]
          :when ns
          :when (= (parse-long shard) (mod (Math/abs (hash (.getPath m))) (parse-long total)))]
    (let [parts (str/split ns #"\.")
          cat (first parts) sub (second parts)]
      (doseq [e (extract m)
              :when (not (done? st (str ns "/" (:name e) "/0")))]
        (dotimes [r (parse-long rounds)]
          (when-not (done? st (str ns "/" (:name e) "/" r))
            (let [body (json/generate-string {:model "halo/qwen4" :max_tokens 512 :messages
                                              [{:role "user" :content
                                                (str "In the jolt Lisp, write 8 DIFFERENT one-line calls to " ns "/" (:name e) " " (:sig e) ", each with a distinct sensible argument. One line per call, no commentary, no fences.\nGround the arguments in this data context: " (nth groundings (mod r (count groundings))) "\n"
                                                     (when (:doc e) (str "\n" (:doc e))))}]})
                  raw (let [pb (ProcessBuilder. ["curl" "-s" "-m" "60" gurl "-H" "content-type: application/json" "-H" (str "authorization: Bearer " gkey) "--data" "@-"])
                            p (.start pb)]
                        (dorun (map #(.write (.getOutputStream p) %) [(.getBytes body "UTF-8")]))
                        (.close (.getOutputStream p))
                        (let [sb (StringBuilder.) b (byte-array 8192) in (.getInputStream p)]
                          (loop [] (let [n (.read in b)] (when (pos? n) (.append sb (String. b 0 n)) (recur))))
                          (.toString sb)))
                  usages (->> (str/split-lines (str (-> (json/parse-string raw true) (get-in [:choices 0 :message :content]))))
                              (map str/trim) (remove str/blank?) (remove #(str/starts-with? % "```")) (remove #(not (str/starts-with? % "("))))]
              (doseq [u usages :when (not (@seen u))]
                (let [res (timeout-call (fn [] (verify ns u)) 25000)]
                  (when (and res (= 0 (:code res)) (not (str/includes? (str (:out res)) "ERR:")) (not (str/blank? (:val res))))
                    (let [line (str (json/generate-string {:ns ns :fn (:name e) :usage u :value (:val res)}) "\n")
                          key (str cat "/" sub)
                          n (get @counters key 1)
                          f (out-file outdir source cat sub shard n)]
                      (spit f line :append true)
                      (when (> (.length (java.io.File. f)) cap-bytes)
                        (swap! counters assoc key (inc n)))
                      (swap! seen conj line)))))
              (mark! st (str ns "/" (:name e) "/" r)))))))))
