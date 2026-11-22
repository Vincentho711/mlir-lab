// RUN: seki-opt --seki-attach-target="seki-target=seki-v1" --seki-tile-ops --split-input-file %s | FileCheck %s

// Multi-head attention (QKV prep: [B,S,H,*D] -> reshape (split) -> [B,S,H,D]
// -> transpose -> [B,H,S,D]. head_dim=128 puts the reshape split in Regime 1 (inner member == tile size).
// This checks that transpose re-tiles reshape's output using its own independently til boundaries.

// CHECK-LABEL: func.func @qkv_prep
// First loop nest: reshape split, H steps by 1
// CHECK: %[[RESHAPED:[0-9]+]] = scf.for
// CHECK: scf.for
// CHECK: scf.for %{{.*}} = %c0 to %c8 step %c1
// CHECK: scf.for
// CHECK: seki.reshape
// Second loop nest: transpose, reading from the reshape's own output,
// H now steps by the normal 128
// CHECK: scf.for
// CHECK: scf.for %{{.*}} = %c0 to %c8 step %c128
// CHECK: scf.for
// CHECK: tensor.extract_slice %[[RESHAPED]][%arg1, %arg5, %arg3, %arg7]
// CHECK-NEXT: seki.transpose %{{.*}} permutation = [0, 2, 1, 3]
func.func @qkv_prep(%x: tensor<4x300x1024xf32>) -> tensor<4x8x300x128xf32> {
    %split = seki.reshape %x : tensor<4x300x1024xf32> -> tensor<4x300x8x128xf32>
    %out = seki.transpose %split permutation = [0, 2, 1, 3] : tensor<4x300x8x128xf32> -> tensor<4x8x300x128xf32>
    return %out : tensor<4x8x300x128xf32>
}

// -----

// Attention output merge, the inverse of QKV prep: [B,H,S,D] -> transpose back -> [B,S,H,D] -> reshape (merge) -> [B,S,H*D].
// head_dim=64 puts the reshape merge in Regime 2 (inner member < tile size): every 128-wide tile of the merge output dim
// spans 2 complete head-indices, visible as 2 in the merge's own extract_slice.
// CHECK-LABEL: func.func @output_merge
// First loop nest: transpose back to [B,S,H,D]. Same rule -- capture on
// the first scf.for line, before anything else consumes it.
// CHECK: %[[TRANSPOSED:[0-9]+]] = scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: seki.transpose %{{.*}} permutation = [0, 2, 1, 3]
// Second loop nest: reshape merge, reading from the transpose's own output
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: tensor.extract_slice %[[TRANSPOSED]][%arg1, %arg3, %{{.*}}, 0] [%{{.*}}, %{{.*}}, 2, 64] [1, 1, 1, 1] : tensor<4x300x8x64xf32> to tensor<?x?x2x64xf32>
// CHECK-NEXT: seki.reshape %{{.*}} : tensor<?x?x2x64xf32> -> tensor<?x?x128xf32>
func.func @output_merge(%attn_out: tensor<4x8x300x64xf32>) -> tensor<4x300x512xf32> {
    %back = seki.transpose %attn_out permutation = [0, 2, 1, 3] : tensor<4x8x300x64xf32> -> tensor<4x300x8x64xf32>
    %out = seki.reshape %back : tensor<4x300x8x64xf32> -> tensor<4x300x512xf32>
    return %out : tensor<4x300x512xf32>
}
