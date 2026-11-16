// RUN: seki-opt --seki-attach-target="seki-target=seki-v1" --seki-tile-ops --split-input-file %s | FileCheck %s

// Relocate case: attention mask broadcast across batch and heads.
// tensor<512x512xf32> -> tensor<4z8x512x512xf32>, broadcast_dims=[2,3].
// Input dims 0,1 map directly to output dims 2,3.
// The new output dims (4,8, neither divisiable by 128) only show up in the broadcast op's own result tile type,
// as dynamic: tensor<128x128xf32> -> <?x?x128x128xf32>

// CHECK-LABEL: func.func @broadcast_mask
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: tensor.extract_slice %arg0[%arg5, %arg7] [128, 128] [1, 1] : tensor<512x512xf32> to tensor<128x128xf32>
// CHECK-NEXT: seki.broadcast %{{.*}} broadcast_dims = [2, 3] : tensor<128x128xf32> -> tensor<?x?x128x128xf32>
func.func @broadcast_mask(%mask: tensor<512x512xf32>) -> tensor<4x8x512x512xf32> {
    %out = seki.broadcast %mask broadcast_dims = [2, 3] : tensor<512x512xf32> -> tensor<4x8x512x512xf32>
    return %out : tensor<4x8x512x512xf32>
}

// -----

// Genuine expand case: per-chanenel scale/bias broadcasting across an irregular batch dim (LayerNorm)
// tensor<1x512xf32> -> tensor<300x512xf32>, broadcast_dims=[0,1].
// CHECK-LABEL: func.func @broadcast_scale_expand
// CHECK: scf.for
// CHECK: scf.for
// CHECK: tensor.extract_slice %arg0[0, %arg3] [1, 128] [1, 1] : tensor<1x512xf32> to tensor<1x128xf32>
// CHECK-NEXT: seki.broadcast %{{.*}} broadcast_dims = [0, 1] : tensor<1x128xf32> -> tensor<?x128xf32>
func.func @broadcast_scale_expand(%scale: tensor<1x512xf32>) -> tensor<300x512xf32> {
    %out = seki.broadcast %scale broadcast_dims = [0, 1] : tensor<1x512xf32> -> tensor<300x512xf32>
    return %out : tensor<300x512xf32>
}
