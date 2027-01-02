;; qa-tooling.jl -- tooling vertical: clj-kondo / clj-paren-repair how-to pairs.
;; For each tool+subcommand, one-shot the model for a how-to question and a
;; config/command answer, then verify by actually running the tool.
;; usage: jolt run qa-tooling.jl <tool-bin> <name> <outdir> [rounds]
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
(defn run-tool [bin args]
  (let [pb (ProcessBuilder. (into [bin] args)) p (.start pb)]
    (.waitFor p)
    (.exitValue p)))
(let [[bin name outdir rounds] *command-line-args*
      rounds-n (or (parse-long rounds) 3)
      st (str outdir "/.qa-tool-" name)
      seen (atom #{})]
  (.mkdirs (java.io.File. outdir))
  (doseq [r (range rounds-n) :let [k (str name "/" r)]
          :when (not (.exists (java.io.File. st (str k ".status"))))]
    (let [prompt (str "For the jolt-ecosystem CLI tool " name " (invoked as `" name "`), "
                      "write 4 how-to Q&A pairs as JSON lines, no fences: "
                      "{\"q\":\"How do I ... ?\",\"cmd\":\"" name " ...\"}. "
                      "Rules: question ends with '?'; cmd is a real invocation of " name ". ")
          body (json/generate-string {:model "halo/qwen4" :max_tokens 700
                                      :messages [{:role :user :content prompt}]})
          content (or (llm-content (curl-post-retry gurl gkey body)) "")
          demos (->> (str/split-lines content) (map str/trim)
                     (remove str/blank?) (remove #(str/starts-with? % "```"))
                     (remove #(not (str/starts-with? % "{"))))]
      (doseq [d demos :when (not (@seen d))]
        (when-let [o (try (json/parse-string d) (catch Exception _ nil))]
          (when (map? o)
            (let [q (get o "q") cmd (get o "cmd")]
              (when (and (string? q) (str/ends-with? (str/trim q) "?") (string? cmd))
                (let [args (->> (str/split cmd #"\s+") (rest))
                      rc (run-tool bin args)]
                  (when (= 0 rc)
                    (let [rec {:ns "tool" :fn name :q q :usage cmd :value ""}]
                      (when-not (@seen rec)
                        (swap! seen conj rec)
                        (spit (str outdir "/qa_tool_" name "_pairs.jsonl")
                              (str (json/generate-string rec) "\n") :append true))))))))))
    (.mkdirs (java.io.File. st))
    (spit (str st "/" k ".status") "done"))
  (println "qa-tooling:" name "done"))))
