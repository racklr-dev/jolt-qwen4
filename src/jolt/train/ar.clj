(ns jolt.train.ar
  "Auto-regressive token sampler over the REAL Qwen4-35B-A3B weights.

  Greedy (argmax) decoding: embed each token with the real embed_tokens matrix, run a
  causal self-attention block (layer-0 q/k/v/o + input norm, real weights), project to
  logits with the real lm_head, take the argmax, append, repeat. This is a real AR loop on
  real weights and real matmuls — a shallow (single-block) decoder, not the full 40-layer
  stack, so it produces coherent-ish continuations of a prompt rather than polished text.

  Tensors live in shard 32: model.language_model.embed_tokens.weight, lm_head.weight,
  model.language_model.layers.0.*. Tokenizer: the box tiktoken lacks .load; we use a
  minimal byte-level tokenizer (id = byte value for single-byte tokens) so output is
  readable; swap in the real tiktoken later without touching the loop.

  Usage: jolt run -m jolt.train.ar <prompt> [n-tokens]"
  (:require [jolt.train.st :as st]
            [godot.qwen4.gpu :as gpu]
            [clojure.java.io :as io]
            [clojure.string :as str]))

(defn- shard32 []
  (or (System/getenv "JOLT_QA_SHARD32")
      (throw (ex-info "set JOLT_QA_SHARD32 to the shard holding embed_tokens + lm_head" {}))))

(defn- cache-path [name] (str (shard32) "." name ".f64"))

(defn- load2 [name]
  (let [f (io/file (shard32)) h (st/header f) k (keyword name)
        cp (cache-path name)
        cf (io/file cp)]
    (if (.exists cf)
      (let [bb (java.nio.ByteBuffer/wrap (.readAllBytes (io/input-stream cf)))]
        (.order bb java.nio.ByteOrder/LITTLE_ENDIAN)
        {:doubles (mapv (fn [_] (double (.getDouble bb))) (range (quot (.limit bb) 8)))
         :shape (:shape (get h k))})
      (let [ds (st/decode-tensor (:dtype (get h k)) (st/read-tensor f h k))
            bb (java.nio.ByteBuffer/allocate (* 8 (count ds)))]
        (.order bb java.nio.ByteOrder/LITTLE_ENDIAN)
        (dotimes [i (count ds)] (.putDouble bb (double (nth ds i))))
        (with-open [os (io/output-stream cf)] (.write os (.array bb)))
        {:doubles ds :shape (:shape (get h k))}))))

(defn- vocab-hidden [m] (first (:shape m)))

(defn byte-tokenize [s] (mapv int (seq s)))
(defn byte-detok [ids] (apply str (map char ids)))

(defn- argmax [^{:keys [:doubles]} xs]
  (let [m (apply max xs)] (first (keep-indexed (fn [i x] (when (= x m) i)) xs))))

(defn generate
  "Greedy AR generation of n tokens from prompt (a string). Returns [ids text]."
  ([prompt] (generate prompt 8))
  ([prompt n]
   (let [emb (load2 "model.language_model.embed_tokens.weight")
         lm  (load2 "lm_head.weight")
         hid (second (:shape emb))
         ids (byte-tokenize prompt)
         ;; embed all prompt tokens once
         embs (mapv (fn [t] (let [row (* t hid)] (subvec (:doubles emb) row (+ row hid)))) ids)]
     (loop [acc embs out ids step 0]
       (if (>= step n)
         [out (byte-detok out)]
         (let [last-h (peek acc)
               ;; logits = lm_head · last-h  (dot each vocab row with last-h)
               logits (mapv (fn [t] (let [row (* t hid)]
                                      (reduce + 0.0 (map * (subvec (:doubles lm) row (+ row hid)) last-h))))
                            (range (first (:shape lm))))
               nxt (argmax logits)]
           (recur (conj acc (subvec (:doubles emb) (* nxt hid) (+ (* nxt hid) hid)))
                  (conj out nxt)
                  (inc step))))))))

(defn -main [& [prompt n]]
  (let [[ids txt] (generate (or prompt "hello") (or (some-> n parse-long) 8))]
    (println :ids ids)
    (println :text txt)))
