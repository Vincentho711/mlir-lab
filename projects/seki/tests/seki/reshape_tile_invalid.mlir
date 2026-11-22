// RUN: seki-opt --seki-attach-target="seki-target=seki-v1" --seki-tile-ops --verify-diagnostics --split-input-file %s

// These errors all come from ReshapeOp's TilingInterface (getReshapeSingleGroupInfo /
// getTileSizes in SekiOps.cpp), not from verify() -- they only fire once --seki-tile-ops
// actually tries to tile the op. See reshape.mlir for the verify()-level element
// count/type checks.

// Flattening 3 dims (experts x capacity x d_model) into 1 at once, e.g. feeding a MoE
// expert buffer into a downstream linear layer. Our tiling only understands pairwise
// merge/split, not an arbitrary-width group.
func.func @flatten_three_dims_at_once(%x: tensor<32x64x128xf32>) -> tensor<262144xf32> {
    // expected-error @+1 {{only merging/splitting exactly two adjacent dimensions is supported, found a group of 3}}
    %out = seki.reshape %x : tensor<32x64x128xf32> -> tensor<262144xf32>
    return %out : tensor<262144xf32>
}

// -----

// Two independent merges in a single reshape (merge batch+channel AND height+width),
// e.g. collapsing a 4D feature map into 2D before pooling/attention. Only a single
// merge/split group is supported per reshape.
func.func @two_independent_merges(%x: tensor<4x8x16x16xf32>) -> tensor<32x256xf32> {
    // expected-error @+1 {{only a single merge/split group is supported, found 2 non-trivial groups}}
    %out = seki.reshape %x : tensor<4x8x16x16xf32> -> tensor<32x256xf32>
    return %out : tensor<32x256xf32>
}

// -----

// Different rank (so the rank-equality guard above doesn't fire first) and same
// element count (24), passing verify()'s count check -- but there is no way to
// partition the rank-3 side's dims [2,3,4] into 2 consecutive groups whose products
// are (4,6) in order, so no legal merge/split grouping exists either way.
func.func @not_a_row_major_grouping(%x: tensor<4x6xf32>) -> tensor<2x3x4xf32> {
    // expected-error @+1 {{input/output shapes are not expressible as a row-major reshape with adjacent-dimension groups}}
    %out = seki.reshape %x : tensor<4x6xf32> -> tensor<2x3x4xf32>
    return %out : tensor<2x3x4xf32>
}

// -----

// Same rank on both sides: not a merge or split, just a relabeling of dimensions.
// A common reshape/transpose mix-up -- this needs a transpose, not a reshape.
func.func @same_rank_is_not_a_merge_or_split(%x: tensor<4x8xf32>) -> tensor<8x4xf32> {
    // expected-error @+1 {{reshape tiling requires input and output ranks to differ (a pure merge or split)}}
    %out = seki.reshape %x : tensor<4x8xf32> -> tensor<8x4xf32>
    return %out : tensor<8x4xf32>
}

// -----

// Splitting an embedding dim into attention heads with a non-hardware-friendly head
// size: head_dim=96 neither divides nor is divided by the 128-wide MAC tile.
func.func @head_dim_incompatible_with_tile(%x: tensor<300x768xf32>) -> tensor<300x8x96xf32> {
    // expected-error @+1 {{merge/split group's inner dimension (size 96) is not compatible with the hardware tile size (128): one must evenly divide the other}}
    %out = seki.reshape %x : tensor<300x768xf32> -> tensor<300x8x96xf32>
    return %out : tensor<300x8x96xf32>
}
