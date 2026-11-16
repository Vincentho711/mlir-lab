// RUN: seki-opt --seki-attach-target="seki-target=seki-v1" --seki-tile-ops %s | FileCheck %s

// Standalone seki.ew_binary, models a residual connection (x + sublayer(x)).

// CHECK-LABEL: func.func @ew_binary_standalone
// CHECK-NOT: seki.fused_computation
// CHECK: scf.for
// CHECK: scf.for
// CHECK: tensor.extract_slice %arg0[%[[OFF0:arg[0-9]+]], %[[OFF1:arg[0-9]+]]] [%[[SZ0:[0-9]+]], %[[SZ1:[0-9]+]]] [1, 1] : tensor<300x100xf32> to tensor<?x?xf32>
// CHECK-NEXT: tensor.extract_slice %arg1[%[[OFF0]], %[[OFF1]]] [%[[SZ0]], %[[SZ1]]] [1, 1] : tensor<300x100xf32> to tensor<?x?xf32>
// CHECK-NEXT: seki.ew_binary< add> %{{.*}}, %{{.*}} : tensor<?x?xf32>
func.func @ew_binary_standalone(%x: tensor<300x100xf32>, %residual: tensor<300x100xf32>) -> tensor<300x100xf32> {
    %out = seki.ew_binary<add> %x, %residual : tensor<300x100xf32>
    return %out : tensor<300x100xf32>
}
