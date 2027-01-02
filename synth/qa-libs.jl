;; qa-libs.jl -- library vertical: "how do I build X in jolt" per library.
;; Reads a library list (one name per line) or a libs dir; for each library the
;; model writes a best-practice Q + snippet. Prose/snippet pairs skip the nREPL
;; gate but are deduped and capped per library.
;; usage: jolt run qa-libs.jl <list-or-dir> <outdir> [rounds]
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
(defn balanced? [^String s]
  (loop [i 0 depth 0 in-str false prev \\]
    (cond
      (>= i (.length s)) (zero? depth)
      :let [c (.charAt s i)]
      (and in-str (= c \\)) (recur (inc i) depth true true)
      (and in-str (= c \") (not prev)) (recur (inc i) depth false false)
      (not in-str)
      (cond
        (= c \() (recur (inc i) (inc depth) false false)
        (= c \)) (recur (inc i) (dec depth) false false)
        :else (recur (inc i) depth false false))
      :else (recur (inc i) depth in-str false))))
(let [[src outdir rounds] *command-line-args*
      rounds-n (or (parse-long rounds) 2)
      libs (if (.isDirectory (java.io.File. src))
             (->> (.listFiles (java.io.File. src)) (filter #(.isDirectory %)) (map #(.getName %)) sort)
             (->> (str/split-lines (slurp src)) (map str/trim) (remove str/blank?)))
      st (str outdir "/.qa-libs")
      perlib (atom {}) seen (atom #{})]
  (.mkdirs (java.io.File. outdir)) (.mkdirs (java.io.File. st))
  (doseq [lib libs :let [k (str "lib/" lib)]
          :when (not (.exists (java.io.File. st (str k ".status"))))]
    (doseq [r (range rounds-n)]
      (let [prompt (str "In the jolt ecosystem there is a library named " lib ". "
                        "Write 2 Q&A pairs as JSON lines, no fences: "
                        "{\"q\":\"How do I ... with " lib " ?\",\"usage\":\"<snippet>\"}. "
                        "Rules: question ends with '?'; usage is a jolt snippet using " lib ". ")
            body (json/generate-string {:model "halo/qwen4" :max_tokens 600
                                        :messages [{:role :user :content prompt}]})
            content (or (llm-content (curl-post-retry gurl gkey body)) "")
            demos (->> (str/split-lines content) (map str/trim)
                       (remove str/blank?) (remove #(str/starts-with? % "```"))
                       (remove #(not (str/starts-with? % "{"))))]
        (doseq [d demos :when (not (@seen d))]
          (when-let [o (try (json/parse-string d) (catch Exception _ nil))]
            (when (map? o)
              (let [q (get o "q") u (get o "usage")]
                (when (and (string? q) (str/ends-with? (str/trim q) "?") (string? u) (balanced? u)
                           (< (get @perlib lib 0) 4))
                  (swap! perlib update lib (fnil inc 0))
                  (swap! seen conj d)
                  (spit (str outdir "/qa_libs_pairs.jsonl")
                        (str (json/generate-string {:ns "library" :fn lib :q q :usage u :value ""}) "\n")
                        :append true))))))))
    (spit (str st "/" k ".status") "done"))
  (println "qa-libs: done" (count libs) "libraries"))
