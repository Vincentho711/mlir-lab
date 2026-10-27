// RUN: seki-opt --seki-fuse-ops %s | FileCheck %s

// Check that five raw ops, reduce -> broadcast -> ew_binary<sub> -> ew_unary<exp> -> reduce<sum>
// -> broadcast -> ew_binary<div>, get fused to softmax
// CHECK-LABEL: func.func @softmax_basic
// CHECK-NOT: seki.reduce
// CHECK-NOT: seki.broadcast
// CHECK: %[[SM:.*]] = seki.softmax %arg0 : tensor<128x128xf32> -> tensor<128x128xf32>
// CHECK: return %[[SM]]
func.func @softmax_basic(%scores: tensor<128x128xf32>) -> tensor<128x128xf32> {
    %m = seki.reduce<max> %scores axis = 1 : tensor<128x128xf32> -> tensor<128xf32> // Reduce every rows max value
    // Broadcast the max value to every column to match the %scores shape
    %m_b = seki.broadcast %m broadcast_dims = [0] : tensor<128xf32> -> tensor<128x128xf32>
    // Subtract the max with each element in the row to normalise, so it doesn't overflow to inf when raised to exp
    %shifted = seki.ew_binary<sub> %scores, %m_b : tensor<128x128xf32>
    // Raise the subtracted value to the exp
    %e = seki.ew_unary<exp> %shifted : tensor<128x128xf32>
    // Sum all the elements up in a row
    %s = seki.reduce<sum> %e axis = 1 : tensor<128x128xf32> -> tensor<128xf32>
    // Broadcast the summed value to every elements in the row
    %s_b = seki.broadcast %s broadcast_dims = [0] : tensor<128xf32> -> tensor<128x128xf32>
    // Divide the exp value with the summed value to get the normalised prob
    %probs = seki.ew_binary<div> %e, %s_b : tensor<128x128xf32>
    return %probs : tensor<128x128xf32>
}
