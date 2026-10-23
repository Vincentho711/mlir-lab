// RUN: seki-opt --seki-attach-target="seki-target=seki-v1" --seki-fuse-ops --seki-tile-ops %s | FileCheck %s

// Test 1: baseline same-type chain. relu must end up INSIDE the loop,
// operating on a genuinely tile-sized (128x256) value -- not outside the
// loop on the full, reassembled 256x256 tensor. This is the original gap
// this phase exists to close.
// CHECK-LABEL: func.func @matmul_relu
// CHECK-NOT: seki.fused_computation
// CHECK: scf.for %[[M:.*]] = %c0 to %c256 step %c128 iter_args(%{{.*}} = %arg2) -> (tensor<256x256xf32>)
// CHECK: scf.for
// CHECK: %[[T:.*]] = seki.matmul
// CHECK: tensor.insert_slice %[[T]] into
// CHECK: }
// CHECK: %[[TILE:.*]] = tensor.extract_slice %{{.*}}[%[[M]], 0] [128, 256] [1, 1] : tensor<256x256xf32> to tensor<128x256xf32>
// CHECK-NEXT: %[[RELU:.*]] = seki.ew_unary< relu> %[[TILE]] : tensor<128x256xf32>
// CHECK-NEXT: tensor.insert_slice %[[RELU]] into %{{.*}}[%[[M]], 0] [128, 256] [1, 1] : tensor<128x256xf32> into tensor<256x256xf32>
// CHECK-NEXT: scf.yield
func.func @matmul_relu(%A: tensor<256x256xbf16>, %B: tensor<256x256xbf16>,
                       %C: tensor<256x256xf32>) -> tensor<256x256xf32> {
    %t = seki.matmul ins(%A, %B : tensor<256x256xbf16>, tensor<256x256xbf16>)
                     outs(%C : tensor<256x256xf32>) -> tensor<256x256xf32>
    %r = seki.ew_unary<relu> %t : tensor<256x256xf32>
    return %r : tensor<256x256xf32>
}

// -----

// Test 2: extra-producer (broadcast). The broadcast must be computed ONCE,
// hoisted outside the loop -- not duplicated per tile, and not left
// referencing a value that gets erased before it's cloned (the hoist-
// ordering bug this case originally caught). Its result is sliced per-tile
// just like any other operand.
// CHECK-LABEL: func.func @matmul_bias_relu
// CHECK: %[[BCAST:.*]] = seki.broadcast %{{.*}} broadcast_dims = [1] : tensor<256xf32> -> tensor<384x256xf32>
// CHECK: scf.for %[[M:.*]] = %c0 to %c384 step %c128
// CHECK: scf.for
// CHECK: seki.matmul
// CHECK: }
// CHECK: %[[TTILE:.*]] = tensor.extract_slice %{{.*}}[%[[M]], 0] [128, 256] [1, 1]
// CHECK: %[[BTILE:.*]] = tensor.extract_slice %[[BCAST]][%[[M]], 0] [128, 256] [1, 1]
// CHECK: %[[ADD:.*]] = seki.ew_binary< add> %[[TTILE]], %[[BTILE]]
// CHECK: %[[RELU:.*]] = seki.ew_unary< relu> %[[ADD]]
// CHECK: tensor.insert_slice %[[RELU]]
// CHECK-NOT: seki.broadcast
func.func @matmul_bias_relu(%A: tensor<384x256xbf16>, %B: tensor<256x256xbf16>,
                            %C: tensor<384x256xf32>, %bias: tensor<256xf32>) -> tensor<384x256xf32> {
    %t = seki.matmul ins(%A, %B : tensor<384x256xbf16>, tensor<256x256xbf16>)
                     outs(%C : tensor<384x256xf32>) -> tensor<384x256xf32>
    %bias_b = seki.broadcast %bias broadcast_dims = [1] : tensor<256xf32> -> tensor<384x256xf32>
    %biased = seki.ew_binary<add> %t, %bias_b : tensor<384x256xf32>
    %act = seki.ew_unary<relu> %biased : tensor<384x256xf32>
    return %act : tensor<384x256xf32>
}

// -----

// Test 3: type-changing chain (ends in seki.cast). The loop must thread a
// NEW, bf16-typed iter_arg (seeded from tensor.empty()) alongside the
// original f32 accumulator -- the existing f32 accumulator can't hold a
// differently-typed value -- and the function must return the new one.
// CHECK-LABEL: func.func @matmul_relu_cast_fuse
// CHECK: %[[DEST:.*]] = tensor.empty() : tensor<256x256xbf16>
// CHECK: %[[LOOP:.*]]:2 = scf.for %[[M:.*]] = %c0 to %c256 step %c128 iter_args(%{{.*}} = %arg2, %[[ACC:.*]] = %[[DEST]]) -> (tensor<256x256xf32>, tensor<256x256xbf16>)
// CHECK: seki.matmul
// CHECK: }
// CHECK: %[[TILE:.*]] = tensor.extract_slice %{{.*}}[%[[M]], 0] [128, 256] [1, 1] : tensor<256x256xf32> to tensor<128x256xf32>
// CHECK: %[[RELU:.*]] = seki.ew_unary< relu> %[[TILE]] : tensor<128x256xf32>
// CHECK: %[[CAST:.*]] = seki.cast %[[RELU]] : tensor<128x256xf32> -> tensor<128x256xbf16>
// CHECK: tensor.insert_slice %[[CAST]] into %[[ACC]][%[[M]], 0] [128, 256] [1, 1] : tensor<128x256xbf16> into tensor<256x256xbf16>
// CHECK: return %[[LOOP]]#1 : tensor<256x256xbf16>
func.func @matmul_relu_cast_fuse(%A: tensor<256x512xbf16>, %B: tensor<512x256xbf16>,
                                 %C: tensor<256x256xf32>) -> tensor<256x256xbf16> {
    %t = seki.matmul ins(%A, %B : tensor<256x512xbf16>, tensor<512x256xbf16>)
                     outs(%C : tensor<256x256xf32>) -> tensor<256x256xf32>
    %r = seki.ew_unary<relu> %t : tensor<256x256xf32>
    %cast = seki.cast %r : tensor<256x256xf32> -> tensor<256x256xbf16>
    return %cast : tensor<256x256xbf16>
}

// -----

// Test 4: non-divisible M (300 / 128 = 2 remainder 44). The clamped tile
// size is a dynamic affine.min, computed deep inside the reduction loop by
// tileUsingSCF; it must be correctly rebuilt at the parallel loop's own
// scope (using that loop's own induction variable) before being reused by
// the epilogue's slice and insert -- reusing the inner-scoped copy directly
// would violate dominance.
// CHECK-LABEL: func.func @matmul_relu_nondivisible
// CHECK: scf.for %[[M:.*]] = %c0 to %c300 step %c128
// CHECK: scf.for
// CHECK: seki.matmul
// CHECK: }
// CHECK: %[[CLAMP:.*]] = affine.min #{{.*}}(%[[M]])
// CHECK: %[[TILE:.*]] = tensor.extract_slice %{{.*}}[%[[M]], 0] [%[[CLAMP]], 256] [1, 1] : tensor<300x256xf32> to tensor<?x256xf32>
// CHECK: %[[RELU:.*]] = seki.ew_unary< relu> %[[TILE]] : tensor<?x256xf32>
// CHECK: tensor.insert_slice %[[RELU]] into %{{.*}}[%[[M]], 0] [%[[CLAMP]], 256] [1, 1] : tensor<?x256xf32> into tensor<300x256xf32>
func.func @matmul_relu_nondivisible(%A: tensor<300x256xbf16>, %B: tensor<256x256xbf16>,
                                    %C: tensor<300x256xf32>) -> tensor<300x256xf32> {
    %t = seki.matmul ins(%A, %B : tensor<300x256xbf16>, tensor<256x256xbf16>)
                     outs(%C : tensor<300x256xf32>) -> tensor<300x256xf32>
    %r = seki.ew_unary<relu> %t : tensor<300x256xf32>
    return %r : tensor<300x256xf32>
}
