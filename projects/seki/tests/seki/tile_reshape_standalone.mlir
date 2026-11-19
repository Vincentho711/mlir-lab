// RUN: seki-opt --seki-attach-target="seki-target=seki-v1" --seki-tile-ops --split-input-file %s | FileCheck %s

// Merge, regime 1, MoE-style expert merge.
// Inner group memeber equals the tile size exactly, every tile stays within one router (expert) index,
// so inputSizes[outer] = 1 and inputSizes[inner] = 128.

// CHECK-LABEL: func.func @reshape_merge_moe
// CHECK: scf.for
// CHECK: scf.for
// CHECK: affine.min
// CHECK: affine.apply
// CHECK: affine.apply
// CHECK: tensor.extract_slice %arg0[%arg1, %{{.*}}, %{{.*}}] [%{{.*}}, 1, 128] [1, 1, 1] : tensor<300x32x128xf32> to tensor<?x1x128xf32>
// CHECK-NEXT: seki.reshape %{{.*}} : tensor<?x1x128xf32> -> tensor<?x128xf32>
func.func @reshape_merge_moe(%x: tensor<300x32x128xf32>) -> tensor<300x4096xf32> {
    %out = seki.reshape %x : tensor<300x32x128xf32> -> tensor<300x4096xf32>
    return %out : tensor<300x4096xf32>
}

// -----
