;; qa-docs.jl -- docs vertical: question -> prose answer per doc section.
;; Enumerates markdown under a docs root, splits on headings, and one-shots the
;; model for Q/A prose pairs (plus an optional runnable snippet). Prose pairs
;; skip the nREPL gate but are deduped and capped per section.
;; usage: jolt run qa-docs.jl <docs-root> <outdir> [rounds]
(require '[clojure.string :as str])
(require '[cheshire.core :as json])
(def home (System/getProperty "user.home"))
(def auth (json/parse-string (slurp (str home "/.nodecode/auth.json")) true))
(def gkey (get-in auth [:api_keys :halo :key]))
(def cfgtxt (slurp (str home "/.nodecode/config.jsonc")))
(def gurl (or (when-let [e (System/getenv "HALO_BASE_URL")] (str e "/chat/completions"))
              (str (or (when-let [i (str/index-of cfgtxt "\"base_url\"")] (subs cfgtxt (+ i 12) (str/index-of cfgtxt "\"" (+ i 12)))) "http://localhost:8080") "/chat/completions")))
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
(defn sections [path]
  (let [ls (str/split-lines (slurp path))]
    (loop [ls ls acc [] cur nil]
      (if (empty? ls) (conj acc cur)
          (let [l (first ls)]
            (if (re-find #"^#{1,3}\s" l)
              (recur (next ls) (conj acc cur) {:head (str/trim l) :body [(str/trim (or (second ls) ""))]})
              (recur (next ls) acc (when cur (update cur :body conj (str/trim l))))))))))
(let [[root outdir rounds] *command-line-args*
      rounds-n (or (parse-long rounds) 2)
      mds (->> (file-seq (java.io.File. root)) (filter #(.isFile %))
               (filter #(str/ends-with? (.getName %) ".md")))
      st (str outdir "/.qa-docs") seen (atom #{})]
  (.mkdirs (java.io.File. outdir)) (.mkdirs (java.io.File. st))
  (doseq [m mds :let [rel (str/replace (.getPath m) (str root "/") "")]
          sec (sections m) :when (:head sec)
          :let [k (str "doc/" rel "/" (:head sec))]
          :when (not (.exists (java.io.File. st (str k ".status"))))]
    (doseq [r (range rounds-n)]
      (let [body (str/join "\n" (take 40 (:body sec)))
            prompt (str "From this jolt docs section (\" " (:head sec) " \"):\n" body "\n"
                        "Write 2 Q&A pairs as JSON lines, no fences: "
                        "{\"q\":\"How/Why ... ?\",\"a\":\"<prose answer>\"}. "
                        "Rules: question ends with '?'; answer is grounded in the section. ")
            body2 (json/generate-string {:model "halo/qwen4" :max_tokens 600
                                         :messages [{:role :user :content prompt}]})
            content (or (llm-content (curl-post-retry gurl gkey body2)) "")
            demos (->> (str/split-lines content) (map str/trim)
                       (remove str/blank?) (remove #(str/starts-with? % "```"))
                       (remove #(not (str/starts-with? % "{"))))]
        (doseq [d demos :when (not (@seen d))]
          (when-let [o (try (json/parse-string d) (catch Exception _ nil))]
            (when (map? o)
              (let [q (get o "q") a (get o "a")]
                (when (and (string? q) (str/ends-with? (str/trim q) "?") (string? a) (not (str/blank? a)))
                  (swap! seen conj d)
                  (spit (str outdir "/qa_docs_pairs.jsonl")
                        (str (json/generate-string {:ns "docs" :fn (:head sec) :q q :a a}) "\n")
                        :append true))))))))
    (spit (str st "/" k ".status") "done"))
  (println "qa-docs: done" (count mds) "files"))
