(ns jolt.train.gpu
  "GPU access for godot-qwen4. jolt.gpu is the API; jolt-rocm shims it on AMD.
  Forward-only here; the gradient step lives in godot.qwen4.real via jolt.gpu.backprop.
  Handle: {:backend :rocm|:jolt.gpu :shape [m n] ...} with :upload! :download :matmul!."
  (:require [clojure.string :as str]))

(def ^:private gpu-ok
  (try (require '[jolt.gpu :as gpu] '[jolt.gpu.matrix :as gmat]) true (catch Throwable _ false)))
(def ^:private rocm-ok
  (try (require '[jolt.rocm :as rocm] '[jolt.ffi :as ffi]) true (catch Throwable _ false)))

(defn gpu-available? [] gpu-ok)
(defn rocm-available? [] rocm-ok)
(defn- backend-up? [b] (try (boolean ((:available? b))) (catch Throwable _ false)))

(def ^:private byte-array-class (type (byte-array 0)))
(defn- bytes? [x] (instance? byte-array-class x))
(defn- flat [data] (if (sequential? (first data)) (mapcat identity data) (vec data)))
(defn- shape-of [data]
  (if (sequential? (first data)) [(count data) (count (first data))] [(count data)]))
(defn- flat->2d [v [m n]]
  (let [v (vec v)] (mapv (fn [i] (subvec v (* i n) (* (inc i) n))) (range m))))
(defn- bytes->f32-le [^bytes b n]
  (let [bb (java.nio.ByteBuffer/wrap b)]
    (.order bb java.nio.ByteOrder/LITTLE_ENDIAN)
    (mapv (fn [_] (double (.getFloat bb))) (range n))))

(defn- rocm-init! []
  (and rocm-ok (try ((requiring-resolve 'jolt.rocm/init!) "/opt/rocm/lib") true (catch Throwable _ false))))

(defn- rocm-upload
  ([data] (rocm-upload data nil))
  ([data shape]
   (let [xs (if (bytes? data) (bytes->f32-le data (quot (alength ^bytes data) 4)) (mapv double (flat data)))
         n  (* 4 (count xs))
         alloc (requiring-resolve 'jolt.ffi/alloc)
         write (requiring-resolve 'jolt.ffi/write)
         hp (alloc (max 1 n))]
     (dotimes [i (count xs)] (write hp :float (float (nth xs i)) (* 4 i)))
     (let [dp ((requiring-resolve 'jolt.rocm/alloc!) n)]
       ((requiring-resolve 'jolt.rocm/copy-h2d!) dp hp n)
       {:backend :rocm :ptr dp :nbytes n :shape (or shape (shape-of data))}))))

(defn- rocm-download [h]
  (let [n (:nbytes h) nf (quot n 4)
        hp ((requiring-resolve 'jolt.rocm/copy-d2h!) (:ptr h) n)
        read (requiring-resolve 'jolt.ffi/read)
        xs (mapv (fn [i] (double (read hp :float (* 4 i)))) (range nf))]
    (if (= 2 (count (:shape h))) (flat->2d xs (:shape h)) xs)))

(defn- rocm-matmul! [a b c]
  (let [[m k] (:shape a) [k2 n] (:shape b)]
    (when (not= k k2) (throw (ex-info "rocm matmul shape mismatch" {:a (:shape a) :b (:shape b)})))
    ((requiring-resolve 'jolt.rocm/gemm!) (:ptr c) (:ptr a) (:ptr b) m n k)
    c))

(defn- jgpu-upload
  ([data] (jgpu-upload data nil))
  ([data shape]
   (let [buf-fn (requiring-resolve 'jolt.gpu/buffer)
         nested (cond (bytes? data) (let [xs (bytes->f32-le data (quot (alength ^bytes data) 4))]
                                      (if (and shape (= 2 (count shape))) (flat->2d xs shape) xs))
                      (sequential? (first data)) data
                      :else (flat data))]
     {:backend :jolt.gpu :buf (buf-fn :float nested) :shape (or shape (shape-of nested))})))

(defn- jgpu-download [h]
  ((requiring-resolve 'jolt.gpu/->vec) (:buf h)))

(defn- jgpu-matmul!
  "c := a·b in place via jolt.gpu.matrix/mm! (the [a b c] form that writes c)."
  [a b c]
  ((requiring-resolve 'jolt.gpu.matrix/mm!) (:buf a) (:buf b) (:buf c))
  c)

(defn rocm-shim-backend [] {:name "jolt-rocm-shim" :available? rocm-init!
  :upload! rocm-upload :download rocm-download :matmul! rocm-matmul!})
(defn jolt-gpu-backend [] {:name "jolt.gpu" :available? (fn [] gpu-ok)
  :upload! jgpu-upload :download jgpu-download :matmul! jgpu-matmul!})
(defn backends [] [(rocm-shim-backend) (jolt-gpu-backend)])

(defn select-backend
  ([] (select-backend (System/getenv "JOLT_QWEN4_GPU")))
  ([pref]
   (let [bs (backends)]
     (case (str/lower-case (or pref "auto"))
       "rocm" (first (filter #(= "jolt-rocm-shim" (:name %)) bs))
       "vulkan" (first (filter #(= "jolt.gpu" (:name %)) bs))
       (first (filter backend-up? bs))))))

(defn status []
  {:jolt.gpu gpu-ok :jolt-rocm rocm-ok :rocm-init (boolean (rocm-init!))
   :backends (mapv (fn [b] {:name (:name b) :available? (backend-up? b)}) (backends))})

(defn verify-matmul!
  "2x3 · 3x2 through the selected backend vs a CPU reference."
  []
  (when-let [b (select-backend)]
    (let [A [[1.0 2.0 3.0] [4.0 5.0 6.0]] B [[7.0 8.0] [9.0 10.0] [11.0 12.0]] C [[0.0 0.0] [0.0 0.0]]
          ha ((:upload! b) A) hb ((:upload! b) B) hc ((:upload! b) C)
          _ ((:matmul! b) ha hb hc) got ((:download b) hc)
          ref [[58.0 64.0] [139.0 154.0]]
          err (apply max (mapcat (fn [gr rr] (mapv (fn [x y] (Math/abs (- x y))) gr rr)) got ref))]
      {:ok (< err 1e-2) :max-err err :got got :ref ref})))
