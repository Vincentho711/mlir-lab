// RUN: seki-opt --seki-attach-target="seki-target=seki-v1" --seki-tile-ops %s | FileCheck %s

// Multi-head attention head-swap : tensor<B,S,H,D> -> tensor<B,H,S,D>, permutation=[0,2,1,3].
// Swapping exactly the 2 middle axes while B and D pass stright through.
// Verifying that the extract_slice's offsets come out correctly un-permutated, the loops nest in output order.
// arg=B, arg3=H, arg5=S, arg7=D, but the input slice reads [arg1, arg5, arg3, arg7], with
// arg3/arg5 swapped, matching permutation=[0,2,1,3].

// CHECK-LABEL: func.func @transpose_head_swap
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: tensor.extract_slice %arg0[%arg1, %arg5, %arg3, %arg7] [%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}] [1, 1, 1, 1] : tensor<4x300x8x64xf32> to tensor<?x?x?x?xf32>
// CHECK-NEXT: seki.transpose %{{.*}} permutation = [0, 2, 1, 3] : tensor<?x?x?x?xf32> -> tensor<?x?x?x?xf32>
func.func @transpose_head_swap(%x: tensor<4x300x8x64xf32>) -> tensor<4x8x300x64xf32> {
    %out = seki.transpose %x permutation = [0, 2, 1, 3] : tensor<4x300x8x64xf32> -> tensor<4x8x300x64xf32>
    return %out : tensor<4x8x300x64xf32>
}
