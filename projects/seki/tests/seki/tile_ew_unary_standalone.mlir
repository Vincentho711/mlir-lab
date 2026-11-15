// RUN: seki-opt --seki-attach-target="seki-target=seki-v1" --seki-tile-ops %s | FileCheck %s

// Standalone seki.ew_unary, not preceded by a matmul/softmax seed, so EpilogueFusionPattern never
// absorbs it into a fused_computation group.
// Models an activation applied directly to a function argument, or right after a reshape/transpose/broadcast,
// which break the fusion chain.

// CHECK-LABEL: func.func @ew_unary_standalone
// CHECK-NOT: seki.fused_computation
// CHECK: scf.for
// CHECK: scf.for
// CHECK: affine.min
// CHECK: affine.min
// CHECK: tensor.extract_slice %arg0[%arg1, %arg3] [%{{.*}}, %{{.*}}] [1, 1] : tensor<300x100xf32> to tensor<?x?xf32>
// CHECK-NEXT: seki.ew_unary< relu> %{{.*}} : tensor<?x?xf32>
// CHECK: tensor.insert_slice
func.func @ew_unary_standalone(%x: tensor<300x100xf32>) -> tensor<300x100xf32> {
    %out = seki.ew_unary<relu> %x : tensor<300x100xf32>
    return %out : tensor<300x100xf32>
}

// -----

// Perfectly tile-aligned input (256, 128, both exact multiples of 128), no affine.min.
// Also, chain 2 standalone ew_unary ops to verify --seki-tile-ops's generic walk discovers and independently tiles both.
// CHECK-LABEL: func.func @ew_unary_aligned_chain
// CHECK-NOT: seki.fused_computation
// CHECK: %[[FIRST:[0-9]+]] = scf.for
// CHECK: scf.for
// CHECK: tensor.extract_slice %arg0[{{.*}}] [128, 128] [1, 1] : tensor<256x128xf32> to tensor<128x128xf32>
// CHECK-NEXT: seki.ew_unary< exp>
// CHECK: scf.for
// CHECK: scf.for
// CHECK: tensor.extract_slice %[[FIRST]][{{.*}}] [128, 128] [1, 1] : tensor<256x128xf32> to tensor<128x128xf32>
// CHECK-NEXT: seki.ew_unary< relu>
func.func @ew_unary_aligned_chain(%x: tensor<256x128xf32>) -> tensor<256x128xf32> {
    %a = seki.ew_unary<exp> %x : tensor<256x128xf32>
    %b = seki.ew_unary<relu> %a : tensor<256x128xf32>
    return %b : tensor<256x128xf32>
}
