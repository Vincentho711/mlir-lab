// RUN: seki-opt --seki-attach-target="seki-target=seki-v1" --seki-fuse-ops --seki-tile-ops %s | FileCheck %s

// Softmax followed by a precision-reducing cast (f32 -> bf16), e.g. before feeding the result
// into a bf16-input matmul. softmax has no reduction dimension of its own.
// CHECK-LABEL: func.func @softmax_then_cast
// CHECK: %[[DEST:.*]] = tensor.empty() : tensor<256x128xbf16>
// CHECK: %[[LOOP:.*]]:2 = scf.for %[[M:.*]] = %c0 to %c256 step %c128 iter_args(%{{.*}} = %{{.*}}, %[[ACC:.*]] = %[[DEST]]) -> (tensor<256x128xf32>, tensor<256x128xbf16>)
// CHECK: %[[SLICE:.*]] = tensor.extract_slice %arg0[%[[M]], 0] [128, 128] [1, 1] : tensor<256x128xf32> to tensor<128x128xf32>
// CHECK: %[[SM:.*]] = seki.softmax %[[SLICE]] : tensor<128x128xf32> -> tensor<128x128xf32>
// CHECK-NEXT: %[[CAST:.*]] = seki.cast %[[SM]] : tensor<128x128xf32> -> tensor<128x128xbf16>
// CHECK: tensor.insert_slice %[[CAST]] into %[[ACC]][%[[M]], 0] [128, 128] [1, 1] : tensor<128x128xbf16> into tensor<256x128xbf16>
// CHECK: return %[[LOOP]]#1 : tensor<256x128xbf16>
func.func @softmax_then_cast(%scores: tensor<256x128xf32>) -> tensor<256x128xbf16> {
    %m = seki.reduce<max> %scores axis = 1 : tensor<256x128xf32> -> tensor<256xf32>
    %m_b = seki.broadcast %m broadcast_dims = [0] : tensor<256xf32> -> tensor<256x128xf32>
    %shifted = seki.ew_binary<sub> %scores, %m_b : tensor<256x128xf32>
    %e = seki.ew_unary<exp> %shifted : tensor<256x128xf32>
    %s = seki.reduce<sum> %e axis = 1 : tensor<256x128xf32> -> tensor<256xf32>
    %s_b = seki.broadcast %s broadcast_dims = [0] : tensor<256xf32> -> tensor<256x128xf32>
    %probs = seki.ew_binary<div> %e, %s_b : tensor<256x128xf32>
    %probs_bf16 = seki.cast %probs : tensor<256x128xf32> -> tensor<256x128xbf16>
    return %probs_bf16 : tensor<256x128xbf16>
}
