(ns jolt.qa.eval
  "Evaluation with a domain checker for Jolt QA: evaluate each usage in a live
  Jolt nREPL and compare to the recorded value/type. Replaces the headless-Godot
  checker (godot.qwen4.eval)."
  (:require [clojure.string :as str]))

(defn jolt-port [] (System/getenv "JOLT_QA_PORT"))

(defn- nrepl-eval
  "Send one form to the nREPL on JOLT_QA_PORT; return the printed result string
  or nil. Uses a tiny bencode-framed eval message -- no client library."
  [form]
  (when-let [p (jolt-port)]
    (throw (ex-info "wire to jolt.nrepl/client" {:form form :port p}))))

(defn promote?
  "Promotion gate: promote when parse + held-out pass meet thresholds. PURE."
  ([metrics] (promote? metrics {:min-parse 0.90 :min-pass 0.80}))
  ([metrics {:keys [min-parse min-pass] :or {min-parse 0.90 min-pass 0.80}}]
   (let [pr (double (or (:script_parse_rate metrics) 0))
         hp (double (or (:held_out_pass metrics) 0))]
     {:promote (and (>= pr min-parse) (>= hp min-pass))
      :script_parse_rate pr :held_out_pass hp
      :min-parse min-parse :min-pass min-pass})))

(defn check-usage
  "Evaluate one QA usage in a live Jolt REPL and compare to the recorded value
  or type. STUB until nrepl-eval is wired."
  [record]
  {:ok nil
   :usage (:usage record)
   :expected (or (:value record) (:type record))
   :note "stub: nrepl-eval not wired"})
