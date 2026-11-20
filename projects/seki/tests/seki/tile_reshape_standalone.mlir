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

// Merge, regime 2 (attention batch + head merge)

// CHECK-LABEL: func.func @reshape_merge_attention
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: affine.min
// CHECK: affine.min
// CHECK: affine.min
// CHECK: affine.apply
// CHECK: affine.apply
// CHECK: tensor.extract_slice %arg0[%{{.*}}, 0, %arg3, %arg5] [%{{.*}}, 8, %{{.*}}, %{{.*}}] [1, 1, 1, 1] : tensor<4x8x300x64xf32> to tensor<?x8x?x?xf32>
// CHECK-NEXT: seki.reshape %{{.*}} : tensor<?x8x?x?xf32> -> tensor<?x?x?xf32>
func.func @reshape_merge_attention(%x: tensor<4x8x300x64xf32>) -> tensor<32x300x64xf32> {
    %out = seki.reshape %x : tensor<4x8x300x64xf32> -> tensor<32x300x64xf32>
    return %out : tensor<32x300x64xf32>
}

// -----
// Split, regime 1 (MoE-style expert split): inner member (128) equals the
// tile size, so getTileSizes forces the OUTER (expert) dimension to step 1
// -- visible directly in the loop bound (step %c1, trip count 32, one
// expert per iteration) -- while the inner dim tiles normally.

// CHECK-LABEL: func.func @reshape_split_moe
// CHECK: scf.for %{{.*}} = %c0 to %c300 step %c128
// CHECK: scf.for %{{.*}} = %c0 to %c32 step %c1
// CHECK: scf.for %{{.*}} = %c0 to %c128 step %c128
// CHECK: affine.min
// CHECK: affine.apply
// CHECK: tensor.extract_slice %arg0[%arg1, %{{.*}}] [%{{.*}}, 128] [1, 1] : tensor<300x4096xf32> to tensor<?x128xf32>
// CHECK-NEXT: seki.reshape %{{.*}} : tensor<?x128xf32> -> tensor<?x1x128xf32>
func.func @reshape_split_moe(%x: tensor<300x4096xf32>) -> tensor<300x32x128xf32> {
    %out = seki.reshape %x : tensor<300x4096xf32> -> tensor<300x32x128xf32>
    return %out : tensor<300x32x128xf32>
}

// -----

// Split, regime 2 (attention head split), inner member is smaller than tile size,
// so getTileSizes forces the inner dim to step by its full extent.
// CHECK-LABEL: func.func @reshape_split_attention
// CHECK: scf.for %{{.*}} = %c0 to %c4 step %c128
// CHECK: scf.for %{{.*}} = %c0 to %c300 step %c128
// CHECK: scf.for %{{.*}} = %c0 to %c8 step %c128
// CHECK: scf.for %{{.*}} = %c0 to %c64 step %c64
// CHECK: affine.min
// CHECK: affine.min
// CHECK: affine.min
// CHECK: affine.apply
// CHECK: affine.apply
// CHECK: tensor.extract_slice %arg0[%arg1, %arg3, %{{.*}}] [%{{.*}}, %{{.*}}, %{{.*}}] [1, 1, 1] : tensor<4x300x512xf32> to tensor<?x?x?xf32>
// CHECK-NEXT: seki.reshape %{{.*}} : tensor<?x?x?xf32> -> tensor<?x?x?x64xf32>
func.func @reshape_split_attention(%x: tensor<4x300x512xf32>) -> tensor<4x300x8x64xf32> {
    %out = seki.reshape %x : tensor<4x300x512xf32> -> tensor<4x300x8x64xf32>
    return %out : tensor<4x300x8x64xf32>
}
