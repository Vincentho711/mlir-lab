// RUN: seki-opt --seki-lower-to-reference %s | FileCheck %s
// RUN: seki-opt --seki-lower-to-reference="poison-as-nan=false" %s | FileCheck %s --check-prefix=KEEP
// RUN: seki-opt --seki-lower-to-reference %s | FileCheck %s --check-prefix=NOSEKI

// Reference lowerings (lib/SekiReferenceLowering.cpp): every op becomes an scf.for nest over its
// result's index space with scalar tensor.extract / arith / math / tensor.insert; no seki op remains.
// NOSEKI-NOT: seki.

// C + sum_k A[m,k] * B[k,n]: the k loop starts from C[m,n] and accumulates in f32.
// CHECK-LABEL: func.func @matmul_f32
// CHECK-SAME:    (%[[A:[a-zA-Z0-9_]+]]: tensor<4x8xf32>, %[[B:[a-zA-Z0-9_]+]]: tensor<8x16xf32>, %[[C:[a-zA-Z0-9_]+]]: tensor<4x16xf32>)
// CHECK:         %[[EMPTY:[a-zA-Z0-9_]+]] = tensor.empty() : tensor<4x16xf32>
// CHECK:         scf.for %[[M:[a-zA-Z0-9_]+]] = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%{{.*}} = %[[EMPTY]]) -> (tensor<4x16xf32>)
// CHECK:           scf.for %[[N:[a-zA-Z0-9_]+]] = %{{.*}} iter_args(%[[T:[a-zA-Z0-9_]+]] = %{{.*}}) -> (tensor<4x16xf32>)
// CHECK:             %[[C0:[a-zA-Z0-9_]+]] = tensor.extract %[[C]][%[[M]], %[[N]]]
// CHECK:             %[[SUM:[a-zA-Z0-9_]+]] = scf.for %[[K:[a-zA-Z0-9_]+]] = %{{.*}} iter_args(%[[ACC:[a-zA-Z0-9_]+]] = %[[C0]]) -> (f32)
// CHECK:               %[[X:[a-zA-Z0-9_]+]] = tensor.extract %[[A]][%[[M]], %[[K]]]
// CHECK:               %[[Y:[a-zA-Z0-9_]+]] = tensor.extract %[[B]][%[[K]], %[[N]]]
// CHECK:               %[[P:[a-zA-Z0-9_]+]] = arith.mulf %[[X]], %[[Y]] : f32
// CHECK:               %[[NEXT:[a-zA-Z0-9_]+]] = arith.addf %[[ACC]], %[[P]] : f32
// CHECK:               scf.yield %[[NEXT]] : f32
// CHECK:             tensor.insert %[[SUM]] into %[[T]][%[[M]], %[[N]]]
func.func @matmul_f32(%a: tensor<4x8xf32>, %b: tensor<8x16xf32>, %c: tensor<4x16xf32>) -> tensor<4x16xf32> {
    %r = seki.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x16xf32>) outs(%c : tensor<4x16xf32>) -> tensor<4x16xf32>
    return %r : tensor<4x16xf32>
}

// transpose_b: B is indexed [n, k].
// CHECK-LABEL: func.func @matmul_transpose_b
// CHECK-SAME:    (%{{.*}}: tensor<4x8xf32>, %[[B:[a-zA-Z0-9_]+]]: tensor<16x8xf32>, %{{.*}}: tensor<4x16xf32>)
// CHECK:         scf.for %[[M:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<4x16xf32>)
// CHECK:           scf.for %[[N:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<4x16xf32>)
// CHECK:             scf.for %[[K:[a-zA-Z0-9_]+]] = {{.*}} -> (f32)
// CHECK:               tensor.extract %[[B]][%[[N]], %[[K]]] : tensor<16x8xf32>
func.func @matmul_transpose_b(%a: tensor<4x8xf32>, %b: tensor<16x8xf32>, %c: tensor<4x16xf32>) -> tensor<4x16xf32> {
    %r = seki.matmul ins(%a, %b : tensor<4x8xf32>, tensor<16x8xf32>) outs(%c : tensor<4x16xf32>) {transpose_b} -> tensor<4x16xf32>
    return %r : tensor<4x16xf32>
}

// bf16 outs: operands and C are extended to f32, the sum is narrowed once, after the k loop.
// CHECK-LABEL: func.func @matmul_bf16_bf16
// CHECK:         %[[C0:[a-zA-Z0-9_]+]] = arith.extf %{{.*}} : bf16 to f32
// CHECK:         %[[SUM:[a-zA-Z0-9_]+]] = scf.for {{.*}} iter_args(%[[ACC:[a-zA-Z0-9_]+]] = %[[C0]]) -> (f32)
// CHECK:           %[[X:[a-zA-Z0-9_]+]] = arith.extf %{{.*}} : bf16 to f32
// CHECK:           %[[Y:[a-zA-Z0-9_]+]] = arith.extf %{{.*}} : bf16 to f32
// CHECK:           %[[P:[a-zA-Z0-9_]+]] = arith.mulf %[[X]], %[[Y]] : f32
// CHECK:           arith.addf %[[ACC]], %[[P]] : f32
// CHECK-NOT:       arith.truncf
// CHECK:           scf.yield
// CHECK:         %[[OUT:[a-zA-Z0-9_]+]] = arith.truncf %[[SUM]] : f32 to bf16
// CHECK:         tensor.insert %[[OUT]]
func.func @matmul_bf16_bf16(%a: tensor<4x8xbf16>, %b: tensor<8x16xbf16>, %c: tensor<4x16xbf16>) -> tensor<4x16xbf16> {
    %r = seki.matmul ins(%a, %b : tensor<4x8xbf16>, tensor<8x16xbf16>) outs(%c : tensor<4x16xbf16>) -> tensor<4x16xbf16>
    return %r : tensor<4x16xbf16>
}

// CHECK-LABEL: func.func @batch_matmul_transpose_b
// CHECK-SAME:    (%[[A:[a-zA-Z0-9_]+]]: tensor<2x4x8xbf16>, %[[B:[a-zA-Z0-9_]+]]: tensor<2x16x8xbf16>, %{{.*}}: tensor<2x4x16xf32>)
// CHECK:         scf.for %[[BATCH:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<2x4x16xf32>)
// CHECK:           scf.for %[[M:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<2x4x16xf32>)
// CHECK:             scf.for %[[N:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<2x4x16xf32>)
// CHECK:               scf.for %[[K:[a-zA-Z0-9_]+]] = {{.*}} -> (f32)
// CHECK:                 tensor.extract %[[A]][%[[BATCH]], %[[M]], %[[K]]]
// CHECK:                 tensor.extract %[[B]][%[[BATCH]], %[[N]], %[[K]]]
func.func @batch_matmul_transpose_b(%a: tensor<2x4x8xbf16>, %b: tensor<2x16x8xbf16>, %c: tensor<2x4x16xf32>) -> tensor<2x4x16xf32> {
    %r = seki.batch_matmul ins(%a, %b : tensor<2x4x8xbf16>, tensor<2x16x8xbf16>) outs(%c : tensor<2x4x16xf32>) {transpose_b} -> tensor<2x4x16xf32>
    return %r : tensor<2x4x16xf32>
}

// CHECK-LABEL: func.func @ew_unary
// CHECK:         %[[ZERO:[a-zA-Z0-9_]+]] = arith.constant 0.000000e+00 : f32
// CHECK:         arith.maximumf %{{.*}}, %[[ZERO]] : f32
// CHECK:         math.exp %{{.*}} : f32
// CHECK:         math.log %{{.*}} : f32
// CHECK:         arith.negf %{{.*}} : f32
// CHECK:         math.absf %{{.*}} : f32
func.func @ew_unary(%x: tensor<4x8xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>, tensor<4x8xf32>, tensor<4x8xf32>, tensor<4x8xf32>) {
    %relu = seki.ew_unary<relu> %x : tensor<4x8xf32>
    %exp = seki.ew_unary<exp> %x : tensor<4x8xf32>
    %log = seki.ew_unary<log> %x : tensor<4x8xf32>
    %neg = seki.ew_unary<neg> %x : tensor<4x8xf32>
    %abs = seki.ew_unary<abs> %x : tensor<4x8xf32>
    return %relu, %exp, %log, %neg, %abs : tensor<4x8xf32>, tensor<4x8xf32>, tensor<4x8xf32>, tensor<4x8xf32>, tensor<4x8xf32>
}

// CHECK-LABEL: func.func @ew_binary
// CHECK:         arith.addf %{{.*}}, %{{.*}} : bf16
// CHECK:         arith.subf %{{.*}}, %{{.*}} : bf16
// CHECK:         arith.mulf %{{.*}}, %{{.*}} : bf16
// CHECK:         arith.divf %{{.*}}, %{{.*}} : bf16
// CHECK:         arith.maximumf %{{.*}}, %{{.*}} : bf16
// CHECK:         arith.minimumf %{{.*}}, %{{.*}} : bf16
func.func @ew_binary(%x: tensor<4x8xbf16>, %y: tensor<4x8xbf16>) -> (tensor<4x8xbf16>, tensor<4x8xbf16>, tensor<4x8xbf16>, tensor<4x8xbf16>, tensor<4x8xbf16>, tensor<4x8xbf16>) {
    %add = seki.ew_binary<add> %x, %y : tensor<4x8xbf16>
    %sub = seki.ew_binary<sub> %x, %y : tensor<4x8xbf16>
    %mul = seki.ew_binary<mul> %x, %y : tensor<4x8xbf16>
    %div = seki.ew_binary<div> %x, %y : tensor<4x8xbf16>
    %max = seki.ew_binary<max> %x, %y : tensor<4x8xbf16>
    %min = seki.ew_binary<min> %x, %y : tensor<4x8xbf16>
    return %add, %sub, %mul, %div, %max, %min : tensor<4x8xbf16>, tensor<4x8xbf16>, tensor<4x8xbf16>, tensor<4x8xbf16>, tensor<4x8xbf16>, tensor<4x8xbf16>
}

// Dynamic dims (tiled IR) come from tensor.dim.
// CHECK-LABEL: func.func @ew_dynamic
// CHECK-SAME:    (%[[X:[a-zA-Z0-9_]+]]: tensor<?x8xf32>)
// CHECK:         %[[D:[a-zA-Z0-9_]+]] = tensor.dim %[[X]], %{{.*}} : tensor<?x8xf32>
// CHECK:         %[[E:[a-zA-Z0-9_]+]] = tensor.empty(%[[D]]) : tensor<?x8xf32>
// CHECK:         scf.for %{{.*}} = %{{.*}} to %[[D]] step %{{.*}} iter_args(%{{.*}} = %[[E]]) -> (tensor<?x8xf32>)
func.func @ew_dynamic(%x: tensor<?x8xf32>) -> tensor<?x8xf32> {
    %r = seki.ew_unary<exp> %x : tensor<?x8xf32>
    return %r : tensor<?x8xf32>
}

// sum from -0.0, max from -inf, min from +inf; sequential over the reduced axis.
// CHECK-LABEL: func.func @reduce
// CHECK-SAME:    (%[[X:[a-zA-Z0-9_]+]]: tensor<4x8xf32>)
// CHECK:         scf.for %[[I:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<4xf32>)
// CHECK:           %[[NZ:[a-zA-Z0-9_]+]] = arith.constant -0.000000e+00 : f32
// CHECK:           scf.for %[[J:[a-zA-Z0-9_]+]] = {{.*}} iter_args(%[[ACC:[a-zA-Z0-9_]+]] = %[[NZ]]) -> (f32)
// CHECK:             %[[V:[a-zA-Z0-9_]+]] = tensor.extract %[[X]][%[[I]], %[[J]]]
// CHECK:             arith.addf %[[ACC]], %[[V]] : f32
// CHECK:         scf.for %[[J2:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<8xf32>)
// CHECK:           %[[NINF:[a-zA-Z0-9_]+]] = arith.constant 0xFF800000 : f32
// CHECK:           scf.for %[[I2:[a-zA-Z0-9_]+]] = {{.*}} iter_args(%[[ACC2:[a-zA-Z0-9_]+]] = %[[NINF]]) -> (f32)
// CHECK:             %[[V2:[a-zA-Z0-9_]+]] = tensor.extract %[[X]][%[[I2]], %[[J2]]]
// CHECK:             arith.maximumf %[[ACC2]], %[[V2]] : f32
// CHECK:         %[[PINF:[a-zA-Z0-9_]+]] = arith.constant 0x7F800000 : f32
// CHECK:         scf.for {{.*}} iter_args(%[[ACC3:[a-zA-Z0-9_]+]] = %[[PINF]]) -> (f32)
// CHECK:           arith.minimumf %[[ACC3]], %{{.*}} : f32
func.func @reduce(%x: tensor<4x8xf32>) -> (tensor<4xf32>, tensor<8xf32>, tensor<4xf32>) {
    %sum = seki.reduce<sum> %x axis = 1 : tensor<4x8xf32> -> tensor<4xf32>
    %max = seki.reduce<max> %x axis = 0 : tensor<4x8xf32> -> tensor<8xf32>
    %min = seki.reduce<min> %x axis = 1 : tensor<4x8xf32> -> tensor<4xf32>
    return %sum, %max, %min : tensor<4xf32>, tensor<8xf32>, tensor<4xf32>
}

// Per row: m = max_j x (from -inf), s = sum_j exp(x - m) (from -0.0), y = exp(x - m) / s.
// CHECK-LABEL: func.func @softmax
// CHECK:         scf.for %[[I:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<4x8xf32>)
// CHECK:           %[[NINF:[a-zA-Z0-9_]+]] = arith.constant 0xFF800000 : f32
// CHECK:           %[[MAX:[a-zA-Z0-9_]+]] = scf.for {{.*}} iter_args(%[[M:[a-zA-Z0-9_]+]] = %[[NINF]]) -> (f32)
// CHECK:             arith.maximumf %[[M]], %{{.*}} : f32
// CHECK:           %[[NZ:[a-zA-Z0-9_]+]] = arith.constant -0.000000e+00 : f32
// CHECK:           %[[SUM:[a-zA-Z0-9_]+]] = scf.for {{.*}} iter_args(%[[S:[a-zA-Z0-9_]+]] = %[[NZ]]) -> (f32)
// CHECK:             %[[D:[a-zA-Z0-9_]+]] = arith.subf %{{.*}}, %[[MAX]] : f32
// CHECK:             %[[E:[a-zA-Z0-9_]+]] = math.exp %[[D]] : f32
// CHECK:             arith.addf %[[S]], %[[E]] : f32
// CHECK:           scf.for %[[J:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<4x8xf32>)
// CHECK:             %[[D2:[a-zA-Z0-9_]+]] = arith.subf %{{.*}}, %[[MAX]] : f32
// CHECK:             %[[E2:[a-zA-Z0-9_]+]] = math.exp %[[D2]] : f32
// CHECK:             %[[Y:[a-zA-Z0-9_]+]] = arith.divf %[[E2]], %[[SUM]] : f32
// CHECK:             tensor.insert %[[Y]] into %{{.*}}[%[[I]], %[[J]]]
func.func @softmax(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %r = seki.softmax %x : tensor<4x8xf32> -> tensor<4x8xf32>
    return %r : tensor<4x8xf32>
}

// A size-1 input dim is read at index 0; a rank-0 input is a scalar.
// CHECK-LABEL: func.func @broadcast
// CHECK-SAME:    (%[[ROW:[a-zA-Z0-9_]+]]: tensor<1x8xf32>, %[[S:[a-zA-Z0-9_]+]]: tensor<f32>)
// CHECK:         scf.for %[[I:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<4x8xf32>)
// CHECK:           scf.for %[[J:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<4x8xf32>)
// CHECK:             %[[Z:[a-zA-Z0-9_]+]] = arith.constant 0 : index
// CHECK:             tensor.extract %[[ROW]][%[[Z]], %[[J]]] : tensor<1x8xf32>
// CHECK:             tensor.extract %[[S]][] : tensor<f32>
func.func @broadcast(%row: tensor<1x8xf32>, %s: tensor<f32>) -> (tensor<4x8xf32>, tensor<4x8xf32>) {
    %a = seki.broadcast %row broadcast_dims = [0, 1] : tensor<1x8xf32> -> tensor<4x8xf32>
    %b = seki.broadcast %s broadcast_dims = [] : tensor<f32> -> tensor<4x8xf32>
    return %a, %b : tensor<4x8xf32>, tensor<4x8xf32>
}

// Result dim i is input dim permutation[i].
// CHECK-LABEL: func.func @transpose
// CHECK-SAME:    (%[[X:[a-zA-Z0-9_]+]]: tensor<2x3x4xf32>)
// CHECK:         scf.for %[[I0:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<4x2x3xf32>)
// CHECK:           scf.for %[[I1:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<4x2x3xf32>)
// CHECK:             scf.for %[[I2:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<4x2x3xf32>)
// CHECK:               tensor.extract %[[X]][%[[I1]], %[[I2]], %[[I0]]] : tensor<2x3x4xf32>
func.func @transpose(%x: tensor<2x3x4xf32>) -> tensor<4x2x3xf32> {
    %r = seki.transpose %x permutation = [2, 0, 1] : tensor<2x3x4xf32> -> tensor<4x2x3xf32>
    return %r : tensor<4x2x3xf32>
}

// Row-major: linearize the result index, delinearize it in the input shape.
// CHECK-LABEL: func.func @reshape
// CHECK-SAME:    (%[[X:[a-zA-Z0-9_]+]]: tensor<4x6xf32>)
// CHECK:         scf.for %[[I:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<3x8xf32>)
// CHECK:           scf.for %[[J:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<3x8xf32>)
// CHECK:             %[[MUL:[a-zA-Z0-9_]+]] = arith.muli %[[I]], %{{.*}} : index
// CHECK:             %[[LIN:[a-zA-Z0-9_]+]] = arith.addi %[[MUL]], %[[J]] : index
// CHECK:             %[[COL:[a-zA-Z0-9_]+]] = arith.remui %[[LIN]], %{{.*}} : index
// CHECK:             %[[Q:[a-zA-Z0-9_]+]] = arith.divui %[[LIN]], %{{.*}} : index
// CHECK:             %[[ROW:[a-zA-Z0-9_]+]] = arith.remui %[[Q]], %{{.*}} : index
// CHECK:             tensor.extract %[[X]][%[[ROW]], %[[COL]]] : tensor<4x6xf32>
func.func @reshape(%x: tensor<4x6xf32>) -> tensor<3x8xf32> {
    %r = seki.reshape %x : tensor<4x6xf32> -> tensor<3x8xf32>
    return %r : tensor<3x8xf32>
}

// A collapse whose result dim is dynamic gets its extent from the reassociation group.
// CHECK-LABEL: func.func @reshape_dynamic
// CHECK-SAME:    (%[[X:[a-zA-Z0-9_]+]]: tensor<?x128xf32>)
// CHECK:         %[[D:[a-zA-Z0-9_]+]] = tensor.dim %[[X]], %{{.*}} : tensor<?x128xf32>
// CHECK:         %[[N:[a-zA-Z0-9_]+]] = arith.muli %{{.*}}, %[[D]] : index
// CHECK:         %[[N2:[a-zA-Z0-9_]+]] = arith.muli %[[N]], %{{.*}} : index
// CHECK:         tensor.empty(%[[N2]]) : tensor<?xf32>
func.func @reshape_dynamic(%x: tensor<?x128xf32>) -> tensor<?xf32> {
    %r = seki.reshape %x : tensor<?x128xf32> -> tensor<?xf32>
    return %r : tensor<?xf32>
}

// CHECK-LABEL: func.func @extract_update
// CHECK-SAME:    (%[[T:[a-zA-Z0-9_]+]]: tensor<4x8xf32>, %[[IDX:[a-zA-Z0-9_]+]]: index, %[[ROW:[a-zA-Z0-9_]+]]: tensor<8xf32>, %[[COL:[a-zA-Z0-9_]+]]: tensor<4xf32>)
// CHECK:         scf.for %[[J:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<8xf32>)
// CHECK:           tensor.extract %[[T]][%[[IDX]], %[[J]]]
// CHECK:         scf.for %[[I:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<4xf32>)
// CHECK:           tensor.extract %[[T]][%[[I]], %[[IDX]]]
// CHECK:         scf.for %[[J2:[a-zA-Z0-9_]+]] = {{.*}} iter_args(%[[D:[a-zA-Z0-9_]+]] = %[[T]]) -> (tensor<4x8xf32>)
// CHECK:           %[[V:[a-zA-Z0-9_]+]] = tensor.extract %[[ROW]][%[[J2]]]
// CHECK:           tensor.insert %[[V]] into %[[D]][%[[IDX]], %[[J2]]]
// CHECK:         scf.for %[[I2:[a-zA-Z0-9_]+]] = {{.*}} iter_args(%[[D2:[a-zA-Z0-9_]+]] = %[[T]]) -> (tensor<4x8xf32>)
// CHECK:           %[[V2:[a-zA-Z0-9_]+]] = tensor.extract %[[COL]][%[[I2]]]
// CHECK:           tensor.insert %[[V2]] into %[[D2]][%[[I2]], %[[IDX]]]
func.func @extract_update(%t: tensor<4x8xf32>, %i: index, %row: tensor<8xf32>, %col: tensor<4xf32>) -> (tensor<8xf32>, tensor<4xf32>, tensor<4x8xf32>, tensor<4x8xf32>) {
    %r = seki.extract<rows> %t, %i : tensor<4x8xf32>, index -> tensor<8xf32>
    %c = seki.extract<cols> %t, %i : tensor<4x8xf32>, index -> tensor<4xf32>
    %ur = seki.update<rows> %row, %i outs(%t : tensor<4x8xf32>) : tensor<8xf32>, index -> tensor<4x8xf32>
    %uc = seki.update<cols> %col, %i outs(%t : tensor<4x8xf32>) : tensor<4xf32>, index -> tensor<4x8xf32>
    return %r, %c, %ur, %uc : tensor<8xf32>, tensor<4xf32>, tensor<4x8xf32>, tensor<4x8xf32>
}

// CHECK-LABEL: func.func @cast
// CHECK:         arith.truncf %{{.*}} : f32 to bf16
// CHECK:         arith.extf %{{.*}} : bf16 to f32
// CHECK:         arith.sitofp %{{.*}} : i32 to f32
// CHECK:         arith.fptosi %{{.*}} : f32 to i8
func.func @cast(%x: tensor<4xf32>, %y: tensor<4xbf16>, %i: tensor<4xi32>) -> (tensor<4xbf16>, tensor<4xf32>, tensor<4xf32>, tensor<4xi8>) {
    %a = seki.cast %x : tensor<4xf32> -> tensor<4xbf16>
    %b = seki.cast %y : tensor<4xbf16> -> tensor<4xf32>
    %c = seki.cast %i : tensor<4xi32> -> tensor<4xf32>
    %d = seki.cast %x : tensor<4xf32> -> tensor<4xi8>
    return %a, %b, %c, %d : tensor<4xbf16>, tensor<4xf32>, tensor<4xf32>, tensor<4xi8>
}

// The region is inlined and its ops lowered by their own hooks; seki.yield is consumed.
// CHECK-LABEL: func.func @fused_computation
// CHECK-SAME:    (%[[A:[a-zA-Z0-9_]+]]: tensor<4x8xbf16>, %[[B:[a-zA-Z0-9_]+]]: tensor<8x16xbf16>, %[[C:[a-zA-Z0-9_]+]]: tensor<4x16xf32>)
// CHECK:         %[[MM:[a-zA-Z0-9_]+]] = scf.for
// CHECK:           tensor.extract %[[C]]
// CHECK:           tensor.extract %[[A]]
// CHECK:         %[[RELU:[a-zA-Z0-9_]+]] = scf.for
// CHECK:           tensor.extract %[[MM]]
// CHECK:           arith.maximumf
// CHECK:         return %[[RELU]]
func.func @fused_computation(%a: tensor<4x8xbf16>, %b: tensor<8x16xbf16>, %c: tensor<4x16xf32>) -> tensor<4x16xf32> {
    %r = seki.fused_computation(%a, %b, %c : tensor<4x8xbf16>, tensor<8x16xbf16>, tensor<4x16xf32>) -> tensor<4x16xf32> {
    ^bb0(%x: tensor<4x8xbf16>, %y: tensor<8x16xbf16>, %acc: tensor<4x16xf32>):
        %t = seki.matmul ins(%x, %y : tensor<4x8xbf16>, tensor<8x16xbf16>) outs(%acc : tensor<4x16xf32>) -> tensor<4x16xf32>
        %u = seki.ew_unary<relu> %t : tensor<4x16xf32>
        seki.yield %u : tensor<4x16xf32>
    }
    return %r : tensor<4x16xf32>
}

// Tiled IR: seki ops inside scf.for and between slices are lowered in place.
// CHECK-LABEL: func.func @tiled
// CHECK:         scf.for %[[T:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<256x128xf32>)
// CHECK:           %[[S:[a-zA-Z0-9_]+]] = tensor.extract_slice
// CHECK:           %[[E:[a-zA-Z0-9_]+]] = scf.for {{.*}} -> (tensor<128x128xf32>)
// CHECK:             tensor.extract %[[S]]
// CHECK:             math.exp
// CHECK:           tensor.insert_slice %[[E]]
func.func @tiled(%x: tensor<256x128xf32>) -> tensor<256x128xf32> {
    %c0 = arith.constant 0 : index
    %c128 = arith.constant 128 : index
    %c256 = arith.constant 256 : index
    %init = tensor.empty() : tensor<256x128xf32>
    %r = scf.for %i = %c0 to %c256 step %c128 iter_args(%acc = %init) -> (tensor<256x128xf32>) {
        %s = tensor.extract_slice %x[%i, 0] [128, 128] [1, 1] : tensor<256x128xf32> to tensor<128x128xf32>
        %e = seki.ew_unary<exp> %s : tensor<128x128xf32>
        %u = tensor.insert_slice %e into %acc[%i, 0] [128, 128] [1, 1] : tensor<128x128xf32> into tensor<256x128xf32>
        scf.yield %u : tensor<256x128xf32>
    }
    return %r : tensor<256x128xf32>
}

// poison-as-nan (default): a float poison pad value becomes NaN; poison-as-nan=false keeps ub.poison.
// CHECK-LABEL: func.func @poison_pad
// CHECK:         %[[NAN:[a-zA-Z0-9_]+]] = arith.constant 0x7FC00000 : f32
// CHECK:         tensor.pad
// CHECK:           tensor.yield %[[NAN]] : f32
// KEEP-LABEL:  func.func @poison_pad
// KEEP:          %[[P:[a-zA-Z0-9_]+]] = ub.poison : f32
// KEEP:          tensor.yield %[[P]] : f32
func.func @poison_pad(%x: tensor<3x4xf32>) -> tensor<4x4xf32> {
    %p = ub.poison : f32
    %padded = tensor.pad %x low[0, 0] high[1, 0] {
    ^bb0(%i: index, %j: index):
        tensor.yield %p : f32
    } : tensor<3x4xf32> to tensor<4x4xf32>
    %r = seki.ew_unary<neg> %padded : tensor<4x4xf32>
    return %r : tensor<4x4xf32>
}
