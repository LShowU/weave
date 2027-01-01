;; bias-dot.wat -- batched dot-product kernel (f32x4 SIMD), used by src/bias-fast.js
;; Build: node bin/build-bias-wasm.mjs  ->  assets/bias-dot.wasm   (wabt is a BUILD-time dep only)
;;
;; Why dot == cosine here: vectors are stored unit-normalized (measured norm = 1.000000 on this
;; library), so src/embed.js's `cosine()` is in fact a plain dot product. Keep this file ASCII:
;; wabt 1.0.39's lexer rejects non-ASCII bytes inside ';' comments (observed: unexpected char).
;;
;; Contract: dots(qPtr, vecsPtr, n, dim, outPtr) writes out[i] = sum_d q[d] * vecs[i*dim + d].
;;   dim must be a multiple of 4 (this repo: 512); callers must fall back to JS otherwise.
;;   768 pages = 48 MiB: anchor pool (11577 windows x 512 x 4B = 23.7 MiB) + card pool + scratch.
(module
  (memory (export "mem") 768)
  (func (export "dots")
    (param $q i32) (param $c0 i32) (param $n i32) (param $dim i32) (param $out i32)
    (local $i i32)
    (local $d i32)
    (local $cbase i32)
    (local $acc v128)
    (local $s f32)
    (local.set $i (i32.const 0))
    (block $done
      (loop $lp
        (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
        (local.set $acc (v128.const f32x4 0 0 0 0))
        (local.set $d (i32.const 0))
        (local.set $cbase
          (i32.add (local.get $c0) (i32.mul (local.get $i) (i32.mul (local.get $dim) (i32.const 4)))))
        (block $dend
          (loop $dlp
            (br_if $dend (i32.ge_u (local.get $d) (local.get $dim)))
            (local.set $acc
              (f32x4.add (local.get $acc)
                (f32x4.mul
                  (v128.load (i32.add (local.get $q) (i32.shl (local.get $d) (i32.const 2))))
                  (v128.load (i32.add (local.get $cbase) (i32.shl (local.get $d) (i32.const 2)))))))
            (local.set $d (i32.add (local.get $d) (i32.const 4)))
            (br $dlp)))
        (local.set $s
          (f32.add
            (f32.add (f32x4.extract_lane 0 (local.get $acc)) (f32x4.extract_lane 1 (local.get $acc)))
            (f32.add (f32x4.extract_lane 2 (local.get $acc)) (f32x4.extract_lane 3 (local.get $acc)))))
        (f64.store
          (i32.add (local.get $out) (i32.shl (local.get $i) (i32.const 3)))
          (f64.promote_f32 (local.get $s)))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $lp)))))
