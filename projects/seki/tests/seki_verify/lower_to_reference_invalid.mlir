// RUN: seki-opt --seki-lower-to-reference --verify-diagnostics --split-input-file %s

// seki_hw ops have no reference lowering until Phase 24.
func.func @seki_hw_matmul(%a: !seki_hw.tile<f32>, %b: !seki_hw.tile<f32>, %c: !seki_hw.tile<f32>) -> !seki_hw.tile<f32> {
    // expected-error @+1 {{'seki_hw.matmul' op has no reference lowering (does not implement SekiReferenceLoweringOpInterface)}}
    %out = seki_hw.matmul ins(%a, %b : !seki_hw.tile<f32>, !seki_hw.tile<f32>)
                          outs(%c : !seki_hw.tile<f32>) -> !seki_hw.tile<f32>
    return %out : !seki_hw.tile<f32>
}

// -----

// The error names every op without a reference, not only the first.
func.func @two_seki_hw_ops(%addr: i64) {
    // expected-error @+1 {{'seki_hw.load' op has no reference lowering}}
    %t = seki_hw.load %addr -> !seki_hw.tile<f32>
    // expected-error @+1 {{'seki_hw.store' op has no reference lowering}}
    seki_hw.store %t, %addr : !seki_hw.tile<f32>
    return
}

// -----

// The types alone do not say which dims of a dynamic reshape are grouped (?x8 -> ? or 8x? -> ?).
func.func @ambiguous_dynamic_reshape(%x: tensor<?x8x?x?xf32>) -> tensor<?x?x?xf32> {
    // expected-error @+2 {{'seki.reshape' op reference lowering cannot infer the dynamic result dims of this reshape}}
    // expected-error @+1 {{failed to legalize operation 'seki.reshape'}}
    %r = seki.reshape %x : tensor<?x8x?x?xf32> -> tensor<?x?x?xf32>
    return %r : tensor<?x?x?xf32>
}

// -----

func.func @ew_binary_integer(%x: tensor<4xi32>, %y: tensor<4xi32>) -> tensor<4xi32> {
    // expected-error @+2 {{'seki.ew_binary' op reference lowering requires a floating-point element type}}
    // expected-error @+1 {{failed to legalize operation 'seki.ew_binary'}}
    %r = seki.ew_binary<add> %x, %y : tensor<4xi32>
    return %r : tensor<4xi32>
}

// -----

// Tiled broadcast with a replicated dynamic result dim: nothing in the op says how many rows to produce.
func.func @replicated_dynamic_broadcast(%x: tensor<1x128xf32>) -> tensor<?x128xf32> {
    // expected-error @+2 {{'seki.broadcast' op reference lowering cannot size a dynamic result dim that is replicated}}
    // expected-error @+1 {{failed to legalize operation 'seki.broadcast'}}
    %r = seki.broadcast %x broadcast_dims = [0, 1] : tensor<1x128xf32> -> tensor<?x128xf32>
    return %r : tensor<?x128xf32>
}
