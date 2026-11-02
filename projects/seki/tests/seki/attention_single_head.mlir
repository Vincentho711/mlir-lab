// RUN: seki-opt --seki-attach-target="seki-target=seki-v1" --seki-fuse-ops --seki-tile-ops %s | FileCheck %s

// Single-head attention with deliberately irregular shapes: S_q=300 (not a
// multiple of 128, exercised THREE times -- once per op's own M-loop),
// d_k=96 (<128, the reduction dim for matmul1, clamps to one iteration),
// S_k=100 (<=128, softmax's bound; also the reduction dim for matmul2,
// clamps to one iteration), d_v=150 (N for matmul2, untiled regardless of
// size). matmul1 and matmul2 each stay bare (seki.softmax isn't
// SekiEpilogueFusableOpInterface, and a seed can't become someone else's
// epilogue), while the five raw softmax ops fuse into one seki.softmax
// that tiles independently in between.
// CHECK-LABEL: func.func @attention_single_head
// CHECK-NOT: seki.reduce
// CHECK-NOT: seki.broadcast

// matmul1: Q @ K^T, M=S_q clamped, K=d_k clamped (single iteration, d_k < 128).
// CHECK: scf.for %[[M1:.*]] = %c0 to %c300 step %c128
// CHECK:   scf.for %[[K1:.*]] = %c0 to %c96 step %c128
// CHECK:     affine.min #{{.*}}(%[[M1]])
// CHECK:     affine.min #{{.*}}(%[[K1]])
// CHECK:     seki.matmul ins({{.*}} : tensor<?x?xbf16>, tensor<100x?xbf16>) outs({{.*}} : tensor<?x100xf32>) {transpose_b} -> tensor<?x100xf32>

// softmax: tiles S_q on its own, S_k=100 untiled, bound-checked internally.
// CHECK: scf.for %[[M2:.*]] = %c0 to %c300 step %c128
// CHECK:   affine.min #{{.*}}(%[[M2]])
// CHECK:   %[[SLICE:.*]] = tensor.extract_slice %{{.*}}[%[[M2]], 0] [%{{.*}}, 100] [1, 1] : tensor<300x100xf32> to tensor<?x100xf32>
// CHECK:   seki.softmax %[[SLICE]] : tensor<?x100xf32> -> tensor<?x100xf32>

// matmul2: probs @ V, M=S_q clamped, K=S_k clamped (single iteration), N=d_v untiled.
// CHECK: scf.for %[[M3:.*]] = %c0 to %c300 step %c128
// CHECK:   scf.for %[[K3:.*]] = %c0 to %c100 step %c128
// CHECK:     affine.min #{{.*}}(%[[M3]])
// CHECK:     affine.min #{{.*}}(%[[K3]])
// CHECK:     seki.matmul ins({{.*}} : tensor<?x?xf32>, tensor<?x150xf32>) outs({{.*}} : tensor<?x150xf32>) -> tensor<?x150xf32>
func.func @attention_single_head(%Q: tensor<300x96xbf16>, %K: tensor<100x96xbf16>,
                                  %acc1: tensor<300x100xf32>, %V: tensor<100x150xf32>,
                                  %acc2: tensor<300x150xf32>) -> tensor<300x150xf32> {
    %scores = seki.matmul ins(%Q, %K : tensor<300x96xbf16>, tensor<100x96xbf16>)
                          outs(%acc1 : tensor<300x100xf32>) {transpose_b} -> tensor<300x100xf32>
    %m = seki.reduce<max> %scores axis = 1 : tensor<300x100xf32> -> tensor<300xf32>
    %m_b = seki.broadcast %m broadcast_dims = [0] : tensor<300xf32> -> tensor<300x100xf32>
    %shifted = seki.ew_binary<sub> %scores, %m_b : tensor<300x100xf32>
    %e = seki.ew_unary<exp> %shifted : tensor<300x100xf32>
    %s = seki.reduce<sum> %e axis = 1 : tensor<300x100xf32> -> tensor<300xf32>
    %s_b = seki.broadcast %s broadcast_dims = [0] : tensor<300xf32> -> tensor<300x100xf32>
    %probs = seki.ew_binary<div> %e, %s_b : tensor<300x100xf32>
    %out = seki.matmul ins(%probs, %V : tensor<300x100xf32>, tensor<100x150xf32>)
                       outs(%acc2 : tensor<300x150xf32>) -> tensor<300x150xf32>
    return %out : tensor<300x150xf32>
}
