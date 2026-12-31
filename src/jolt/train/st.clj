(ns jolt.train.st
  "Minimal safetensors reader for jolt. A .safetensors file is a little-endian u64 header
  length, then that many bytes of JSON {tensor-name {dtype shape data_offsets}, ... ,
  \"__metadata__\"?}, then the tensor data blob.

  header reads ONLY the header bytes (never the tensor blob) — the previous version used
  (slurp ins :length n), but clojure's slurp ignores :length on a stream and read the whole
  file, so loading a 106GB model pulled all 106GB per shard and thrashed the box. read-tensor
  seeks straight to a tensor's data_offsets and reads just those bytes.

  Decoding: bf16 is the TOP 16 bits of fp32, so a little-endian bf16 pair [lo hi] decodes to
  fp32 with bits (hi<<16). f32 is 4 little-endian bytes. The old bf16 decoder read the LOW
  byte (wrong); this reads the high byte."
  (:require [clojure.java.io :as io] [clojure.data.json :as json] [clojure.string :as str]))

(defn- keywordize
  "Recursively keywordize map keys (jolt json/read-str returns string keys)."
  [x]
  (cond
    (map? x) (into {} (map (fn [[k v]] [(keyword (str k)) (keywordize v)]) x))
    (sequential? x) (mapv keywordize x)
    :else x))

(defn- read-n-bytes
  "Read exactly n bytes from ins into a byte array (bounded read loop; throws on early EOF)."
  [^java.io.InputStream ins ^long n]
  (let [b (byte-array n)]
    (loop [off 0]
      (if (< off n)
        (let [r (.read ins b off (- n off))]
          (if (neg? r)
            (throw (ex-info "unexpected EOF reading safetensors" {:want n :read off}))
            (recur (+ off r))))
        b))))

(defn- u64-le
  "Read 8 little-endian bytes as an unsigned long."
  [^java.io.InputStream ins]
  (let [bs (read-n-bytes ins 8)]
    (reduce + (map-indexed (fn [i b] (* (if (< b 0) (+ b 256) b) (Math/pow 256 i))) bs))))

(defn header
  "Parse a safetensors file's header map (tensor-name -> {dtype shape data_offsets}).
   Reads ONLY the u64 length + that many header bytes — never the tensor blob."
  ^java.util.Map [^java.io.File f]
  (with-open [ins (io/input-stream f)]
    (let [len (u64-le ins)
          hby (read-n-bytes ins (long len))]
      (keywordize (json/read-str (String. hby "UTF-8"))))))

(defn- bf16-bytes->doubles
  "Decode little-endian bf16 bytes into doubles: each pair [lo hi], hi is the top 16 bits
   of fp32, so fp32 bits = hi<<16."
  [^bytes b]
  (mapv (fn [i]
          (let [lo (bit-and 0xff (int (nth b (* 2 i))))
                hi (bit-and 0xff (int (nth b (inc (* 2 i)))))]
            (double (Float/intBitsToFloat (bit-or (bit-shift-left hi 24) (bit-shift-left lo 16))))))
        (range (/ (alength b) 2))))

(defn- f32-bytes->doubles
  "Decode little-endian f32 bytes (4 per value) into doubles."
  [^bytes b]
  (mapv (fn [i]
          (let [o (* 4 i)
                b0 (bit-and 0xff (int (nth b o)))
                b1 (bit-and 0xff (int (nth b (inc o))))
                b2 (bit-and 0xff (int (nth b (+ o 2))))
                b3 (bit-and 0xff (int (nth b (+ o 3))))
                bits (+ b0 (* 256 (+ b1 (* 65536 (+ b2 (* 16777216 b3))))))]
            (double (Float/intBitsToFloat bits))))
        (range (/ (alength b) 4))))

(defn decode-tensor
  "Decode a tensor's raw bytes to a flat vector of doubles by dtype (:bf16 / :f32 / :f16)."
  [dtype ^bytes b]
  (case (keyword (clojure.string/lower-case (name dtype)))
    :bf16 (bf16-bytes->doubles b)
    :f32  (f32-bytes->doubles b)
    ;; f16 not needed for qwen4 (bf16/f32 only); surface it rather than mis-decode
    (throw (ex-info "unsupported safetensors dtype" {:dtype dtype}))))

(defn read-tensor
  "Read one tensor's raw bytes from the file given its header entry (seek to data_offsets,
   read exactly the tensor's byte range). Returns the byte array; decode with decode-tensor."
  ^bytes [^java.io.File f hdr name]
  (let [e (get hdr name)
        [off0 off1] (:data_offsets e)
        n (- off1 off0)]
    (with-open [ins (io/input-stream f)]
      (.skip ins off0)
      (read-n-bytes ins n))))
