(ns jolt.train.finetune
  "Jolt-native finetune driver over the Jolt QA corpus. Replaces the gdscript
  finetune; the gradient step is jolt.autograd.finetune, no Python.

  Each record {instruction input output} becomes one (xs, ts) pair with the
  prompt (instruction + input) on the left and the completion (output) on the
  right, separated by a sentinel vector, so the block sees prompt -> answer
  rather than a bag of hashed chars.

  Usage: jolt run -m jolt.train.finetune <qa.jsonl> <epochs> [lr] [out-dir]"
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [jolt.autograd.finetune :as ft]
            [jolt.autograd.block :as block]))

(defn load-data [path]
  (mapv #(json/read-json %) (str/split-lines (slurp path))))

(def ^:private d 3)
(def ^:private seq-len 6)

(defn- str->codes
  "Deterministic per-char code in [0,1). Jolt lacks char->int so we hash and
  normalize; deterministic across runs and resumes."
  [^String s]
  (mapv (fn [c] (/ (double (mod (hash c) 1000)) 1000.0)) s))

(defn encode-record
  "prompt = instruction + input, completion = output. xs = prompt chars padded
  to seq-len, ts = completion chars padded to seq-len. Both are seq-len x d."
  [{:keys [instruction input output]}]
  (let [prompt (str instruction "\n" input "\n||\n")
        comp   (str output)
        pc     (str->codes prompt)
        cc     (str->codes comp)
        at     (fn [v i] (if (< i (count v)) (nth v i) 0.0))
        vec3   (fn [v i] [(at v i) (at v (+ i 1)) (at v (+ i 2))])
        xs     (mapv #(vec3 pc %) (range seq-len))
        ts     (mapv #(vec3 cc %) (range seq-len))]
    [xs ts]))

(defn -main
  ([data-path] (-main data-path nil nil nil))
  ([data-path epochs-s lr-s out-dir]
   (let [records (load-data data-path)
         data    (mapv encode-record records)
         n       (count data)
         epochs  (if epochs-s (Integer/parseInt epochs-s) 1)
         target  (* epochs n)
         lr      (if lr-s (Double/parseDouble lr-s) 0.1)
         out     (or out-dir "runs/jolt-qa")
         _       (.mkdirs (io/file out))
         ckpt    (ft/ckpt-path out)
         params  (mapv (fn [i] (* 0.2 (Math/sin (+ 1.0 i)))) (range 129))
         [_ curve] (ft/finetune-resumable block/block-loss
                                          block/block-train-backward
                                          params data target lr ckpt)]
     (println (str "records=" n " epochs=" epochs
                   " target-steps=" target " lr=" lr " ckpt=" ckpt))
     (println (str "final-loss=" (last curve)
                   " steps-done=" (count curve))))))
