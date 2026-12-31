;; qa-synth3.jl -- Q&A-schema QA generator (the corrected vertical).
;; Emits one JSON record per line:
;;   {ns,fn,qualified,q,usage,value,value_type,signature}
;; The teacher produces {q,usage} demonstrations; usage must be fully qualified
;; and syntactically balanced; value + value_type come from live nREPL eval.
;; Idempotent via <source>/.qa-state3 per-def checkpoints; dedups on usage.
;; usage: jolt run qa-synth3.jl <source> <outdir> [shard] [total] [port] [rounds]
(require '[clojure.string :as str])
(require '[cheshire.core :as json])
(def home (System/getProperty "user.home"))
(def auth (json/parse-string (slurp (str home "/.nodecode/auth.json")) true))
(def gkey (get-in auth [:api_keys :halo :key]))
(def cfgtxt (slurp (str home "/.nodecode/config.jsonc")))
(def gurl (or (System/getenv "HALO_BASE_URL")
              (str (second (re-find #"\"halo\"\s*:\s*\{[^}]*?\"base_url\"\s*:\s*\"([^\"]+)\"" cfgtxt)) "/chat/completions")))
(def cap-bytes 1048576)
(def max-per-fn 6) ;; cap floods: at most this many records per (ns,fn)
;; jolt-domain grounding contexts, rotated per round (McKenna et al. LREC2026).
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

;; run one form over the nREPL; return {:out raw :val VALUE-line :code exit}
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

;; syntactic sanity: balanced parens/brackets and even quote count.
(defn balanced? [s]
  (let [p (frequencies s)
        q (- (get p \( 0) (get p \) 0))
        b (- (get p \[ 0) (get p \] 0))]
    (and (zero? q) (zero? b) (even? (get p \" 0)))))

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
      st (str root "/.qa-state3")
      seen (atom #{})
      perfn (atom {})]
  (doseq [m (modules root)
          :let [ns (ns-of m)]
          :when ns
          :when (= (parse-long shard) (mod (Math/abs (hash (.getPath m))) (parse-long total)))]
    (let [parts (str/split ns #"\.") cat (first parts) sub (second parts)]
      (doseq [e (extract m)
              :when (not (done? st (str ns "/" (:name e) "/0")))]
        (dotimes [r (parse-long rounds)]
          (when-not (done? st (str ns "/" (:name e) "/" r))
            (let [body (json/generate-string {:model "halo/qwen4" :max_tokens 700 :messages
                                              [{:role "user" :content
                                                (str "For the jolt function " ns "/" (:name e) " with signature " (:sig e)
                                                     ", write 6 Q&A demonstrations. One JSON object per line, no fences: "
                                                     "{\"q\":\"How do I ... ?\",\"usage\":\"(" ns "/" (:name e) " ...)\"}. "
                                                     "The usage must be fully qualified (" ns "/" (:name e) " ...) and syntactically balanced. "
                                                     "Ground the arguments in: " (nth groundings (mod r (count groundings))) ". "
                                                     (when (:doc e) (str "Doc: " (:doc e))) ".")}]} )
                  raw (let [pb (ProcessBuilder. ["curl" "-s" "-m" "60" gurl "-H" "content-type: application/json" "-H" (str "authorization: Bearer " gkey) "--data" "@-"])
                            p (.start pb)]
                        (dorun (map #(.write (.getOutputStream p) %) [(.getBytes body "UTF-8")]))
                        (.close (.getOutputStream p))
                        (let [sb (StringBuilder.) b (byte-array 8192) in (.getInputStream p)]
                          (loop [] (let [n (.read in b)] (when (pos? n) (.append sb (String. b 0 n)) (recur))))
                          (.toString sb)))
                  demos (->> (str/split-lines (str (-> (json/parse-string raw true) (get-in [:choices 0 :message :content]))))
                             (map str/trim) (remove str/blank?) (remove #(str/starts-with? % "```")))]
              (doseq [d demos
                      :when (not (@seen d))]
                (when-let [o (try (json/parse-string d true) (catch Exception _ nil))]
                  (let [q (get o "q") u (get o "usage")]
                    (when (and q u (str/starts-with? u "(") (balanced? u) (str/includes? u (str ns "/")))
                      (let [key (str ns "/" (:name e))]
                        (when (< (get @perfn key 0) max-per-fn)
                          (let [v (timeout-call (fn [] (nrepl (str "(require (quote " ns ")) " u)) port)
                                t (timeout-call (fn [] (nrepl (str "(require (quote " ns ")) (type " u))) port)]
                            (when (and v (= 0 (:code v)) (not (str/includes? (str (:out v)) "ERR:")) (not (str/blank? (:val v))))
                              (let [rec (json/generate-string {:ns ns :fn (:name e) :qualified (str ns "/" (:name e))
                                                               :q q :usage u :value (:val v)
                                                               :value_type (or (:val t) "") :signature (:sig e)})
                                    line (str rec "\n")
                                    n (get @perfn key 0)
                                    f (out-file outdir source cat sub shard 1)]
                                (spit f line :append true)
                                (swap! perfn assoc key (inc n))
                                (swap! seen conj d)))))))))
              (mark! st (str ns "/" (:name e) "/" r)))))))))
