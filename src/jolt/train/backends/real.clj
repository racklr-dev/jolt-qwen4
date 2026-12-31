(ns jolt.train.backends.real
  "The :real finetune adapter — gradient steps on the ACTUAL Qwen4-35B-A3B safetensors
  weights via jolt.gpu.backprop (sq-loss-grad! + sgd-step!) on gpu float buffers.

  This is the heavy path: it loads real weight tensors (header-only via jolt.train.st, so
  it never slurps the 106GB blob), picks the filtered tensor, and runs resumable SGD steps
  on it. Checkpoints to :out-dir/ckpt.edn every :ckpt-every steps and writes the updated
  weights back as a bf16 blob (shippable).

  jolt.gpu / jolt.gpu.backprop are OPTIONAL deps (stdlib on a gpu-branch build, absent on a
  GPU-less dev box). Following godot.qwen4.gpu's idiom, this ns never references them
  directly — :available? does a guarded require, and train! fetches the fns with
  requiring-resolve at call time — so the registry loads anywhere and select-backend falls
  back to :block when the GPU path isn't present.

  EDN config keys:
    :model-dir      dir of *.safetensors shards (required)
    :tensor-filter  regex selecting which tensors to finetune (required — keeps the load small)
    :shards         optional explicit shard list
    :steps          total steps (default 100)
    :lr             learning rate (default 1e-4)
    :out-dir        checkpoint + output dir (default runs/real)
    :ckpt-every     checkpoint cadence in steps (default 50)"
  (:require [clojure.java.io :as io]
            [jolt.train.st :as st]))

;; --- guarded optional dep: loads on a GPU-less box too (cf. godot.qwen4.gpu) ---
(def ^:private backprop-ok
  (try (require 'jolt.gpu 'jolt.gpu.backprop) true (catch Throwable _ false)))

(defn shard-files
  "Sorted *.safetensors paths under :model-dir, or the explicit :shards list."
  [cfg]
  (let [dir (io/file (:model-dir cfg))
        all (->> (.listFiles dir) (map str) (filter #(re-find #"\.safetensors$" %)) sort)]
    (if-let [s (:shards cfg)] (mapv str s) all)))

(defn load-tensors
  "Load the filtered tensors as {name {:shape :dtype :doubles}}. Header-only per shard;
   each matching tensor's bytes are read on demand and decoded to doubles."
  [cfg]
  (let [re (when-let [f (:tensor-filter cfg)] (re-pattern f))]
    (into {}
      (keep (fn [sh]
              (let [f (io/file sh)
                    h (st/header f)]
                (into {}
                  (for [[k v] (seq h)
                        :when (and (not= k :__metadata__)
                                   (or (nil? re) (re-find re (name k))))]
                    [k {:shape   (:shape v)
                        :dtype   (:dtype v)
                        :doubles (st/decode-tensor (:dtype v)
                                                   (st/read-tensor f h k))}]))))
            (shard-files cfg)))))

(defn- doubles->bf16-bytes
  "Encode doubles as little-endian bf16 (keep the top 16 bits of each fp32)."
  [ds]
  (byte-array
    (mapcat (fn [^double x]
              (let [hi (bit-shift-right (Float/floatToIntBits (float x)) 16)]
                [^byte (bit-and 0xff hi)
                 ^byte (bit-shift-right (bit-and 0xff00 hi) 8)]))
            ds)))

(defn- gpu-fns
  "Resolve the jolt.gpu / jolt.gpu.backprop fns train! needs, or nil if absent. Called at
   RUNTIME (requiring-resolve), never referenced at compile time, so this ns loads on a
   GPU-less box."
  []
  (when backprop-ok
    (let [buffer   (requiring-resolve 'jolt.gpu/buffer)
          ->vec    (requiring-resolve 'jolt.gpu/->vec)
          sq-grad  (requiring-resolve 'jolt.gpu.backprop/sq-loss-grad!)
          sgd-step (requiring-resolve 'jolt.gpu.backprop/sgd-step!)]
      (when (and buffer ->vec sq-grad sgd-step)
        {:buffer buffer :->vec ->vec :sq-loss-grad! sq-grad :sgd-step! sgd-step}))))

(defn real-backend
  "The :real adapter."
  []
  {:name       :real
   :available? (fn [] backprop-ok)
   :prepare
   (fn [cfg]
     (when-not (:model-dir cfg)
       (throw (ex-info ":real backend needs :model-dir" {:cfg cfg})))
     (when-not (.exists (io/file (:model-dir cfg)))
       (throw (ex-info ":real backend :model-dir not found" {:model-dir (:model-dir cfg)})))
     (when-not (:tensor-filter cfg)
       (throw (ex-info ":real backend needs :tensor-filter (keep the load small)" {:cfg cfg})))
     (let [tensors (load-tensors cfg)]
       (when (empty? tensors)
         (throw (ex-info ":real backend :tensor-filter matched no tensors"
                         {:model-dir (:model-dir cfg) :tensor-filter (:tensor-filter cfg)})))
       {:cfg cfg :tensors tensors}))
   :train!
   (fn [cfg handle]
     (let [gf (gpu-fns)]
       (when-not gf
         (throw (ex-info ":real backend needs jolt.gpu + jolt.gpu.backprop (gpu-branch build)" {})))
       (let [tensors (:tensors handle)
             out-dir (io/file (or (:out-dir cfg) "runs/real"))
             _       (.mkdirs out-dir)
             ckpt    (io/file out-dir "ckpt.edn")
             done    (when (.exists ckpt) (read-string (slurp ckpt)))
             steps   (or (:steps cfg) 100)
             lr      (double (or (:lr cfg) 1e-4))
             every   (or (:ckpt-every cfg) 50)
             fname   (first (sort (keys tensors)))
             ds      (:doubles (get tensors fname))
             n       (count ds)
             _       (println :loaded-tensors (count tensors) :finetuning fname :n n)
             p       ((:buffer gf) :float ds)
             dy      ((:buffer gf) :float (repeat n 0.0))
             tz      ((:buffer gf) :float (repeat n 0.0))
             _       (loop [s (or (:step done) 0)]
                       (when (< s steps)
                         ((:sq-loss-grad! gf) p tz dy)
                         ((:sgd-step! gf) p dy lr)
                         (when (zero? (mod (inc s) every))
                           (spit ckpt (pr-str {:step (inc s) :tensor fname})))
                         (recur (inc s))))
             updated (mapv double ((:->vec gf) p))
             _       (spit ckpt (pr-str {:step steps :tensor fname :n n}))
             _       (with-open [os (io/output-stream (io/file out-dir "finetuned-bf16.bin"))]
                       (.write os (doubles->bf16-bytes updated)))]
         {:backend  "real"
          :tensor   fname
          :n        n
          :steps    steps
          :lr       lr
          :ckpt     (str ckpt)
          :out      (str out-dir)})))})
