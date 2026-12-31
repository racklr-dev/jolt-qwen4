(ns jolt.qa.testrunner
  (:require [jolt.qa.convert :as c]
            [jolt.qa.corpus :as corpus]
            [jolt.train.backends :as b]
            [jolt.train.config :as cfg]
            [jolt.qa.eval :as e]
            [clojure.string :as str]))

(def fails (atom 0))

(defn- check [name thunk]
  (try
    (if (thunk) (println "PASS" name)
        (do (println "FAIL" name) (swap! fails inc)))
    (catch Throwable ex
      (println "FAIL" name (ex-message ex)) (swap! fails inc))))

(defn- run-all []
  (check "convert: rejects unbalanced usage"
         #(= [:reject :unbalanced]
             ((juxt identity) (c/normalize-record
                {:ns "x" :fn "f" :usage "(f [1 2" :value "ok"}))))
  (check "convert: rejects empty value"
         #(= :empty-answer
             (second (c/normalize-record {:ns "x" :fn "f" :usage "(f)" :value ""}))))
  (check "convert: accepts value"
         #(= :ok (first (c/normalize-record {:ns "x" :fn "f" :usage "(f 1)" :value "1"}))))
  (check "convert: dedups on (ns,fn,usage)"
         (fn []
           (let [{:keys [stats]}
                 (c/convert [{:ns "a" :fn "f" :usage "(f 1)" :value "1"}
                             {:ns "a" :fn "f" :usage "(f 1)" :value "1"}])]
             (and (= 2 (:in stats)) (= 1 (:out stats))))))
  (check "convert: prefers value over type"
         #(= "1" (:output (second (c/normalize-record
                                    {:ns "a" :fn "f" :usage "(f)" :value "1" :type "Int"})))))
  (check "convert: falls back to type"
         #(= "Int" (:output (second (c/normalize-record
                                      {:ns "a" :fn "f" :usage "(f)" :value "" :type "Int"})))))
  (check "backends: select returns qlora-bridge default"
         #(= "qlora-bridge" (:name (b/select-backend "qlora-bridge"))))
  (check "backends: trainer-command includes qlora_finetune.py"
         #(str/includes? (b/trainer-command {:steps 6} "/tmp/d.jsonl" "/tmp/out")
                         "qlora_finetune.py"))
  (check "config: tier2 includes GDN trunk"
         #(let [s (set (cfg/target-modules))]
            (and (contains? s :in_proj_qkv) (contains? s :out_proj) (contains? s :q_proj))))
  (check "eval: promote gate"
         #(and (:promote (e/promote? {:script_parse_rate 0.95 :held_out_pass 0.85}))
               (not (:promote (e/promote? {:script_parse_rate 0.5 :held_out_pass 0.5})))))
  (println (if (zero? @fails) "ALL-TESTS-PASS" (str "TEST-FAILURES: " @fails)))
  (System/exit (if (zero? @fails) 0 1)))

(defn -main [& _] (run-all))
