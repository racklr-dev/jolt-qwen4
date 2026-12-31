(ns jolt.qa.emit
  "CLI wrapper: qa-pairs.jsonl -> finetune JSONL."
  (:require [jolt.qa.convert :as c]))

(defn -main [& [in out]]
  (c/-main (or in "qa-pairs.jsonl") (or out "data/jolt-qa.jsonl")))
