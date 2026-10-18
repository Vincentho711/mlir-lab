#include "seki/SekiFusedRegionTiling.h"
#include "seki/SekiOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir::seki {

llvm::SmallVector<mlir::Operation *> getFusedComputationMainChain(FusedComputationOp op) {
    mlir::Block &body = op.getBody().front();
    llvm::SmallVector<mlir::Operation *> chain;

    // The seed is always the first op in the body by construction.
    // EpilogueFusionPattern always put the originating matmul/ batch_matmul
    // first.
    // We walk forward from seed until the end.
    mlir::Operation *cur = &body.front();
    chain.push_back(cur);

    while (true) {
        mlir::Value chainValue = cur->getResult(0);
        // Closed group region gurantess chainValue has exactly one use.
        if (!chainValue.hasOneUse())
            break; // Shouldn't happen if EpilogueFusion has occured properly.
        mlir::Operation *consumer = *chainValue.getUsers().begin();
        if (mlir::isa<YieldOp>(consumer))
            break; // reached the end of the chain
        chain.push_back(consumer);
        cur = consumer;
    }
    return chain;
}

// Rebuilds `op` (a main-chain op from inside a fused_computation body) at the given tile.
mlir::Operation *rebuildMainChainOpAtTile(mlir::OpBuilder &b, mlir::Operation *op,
                                          mlir::IRMapping &outerMapping, mlir::IRMapping &tileMapping,
                                          llvm::ArrayRef<mlir::OpFoldResult> offsets, llvm::ArrayRef<mlir::OpFoldResult> sizes) {
    // Lazily resolve any operand not already tile-sized this iteration.
    for (mlir::Value operand : op->getOperands()) {
        if (tileMapping.lookupOrNull(operand))
            continue; // already rebuilt earlier in this same tile iteration

        // Not yet tile-sized: find its full-size source from a block arg's real outer value, or an extra-producer's
        // outer-scope clone and slice that.
        mlir::Value fullSizeSource = outerMapping.lookupOrDefault(operand);
        auto fullType = mlir::cast<mlir::RankedTensorType>(fullSizeSource.getType());
        llvm::SmallVector<int64_t> tileShape;
        for (mlir::OpFoldResult size : sizes)
            tileShape.push_back(*mlir::getConstantIntValue(size));
        auto tileType = mlir::RankedTensorType::get(tileShape, fullType.getElementType());
        llvm::SmallVector<mlir::OpFoldResult> strides(offsets.size(), b.getIndexAttr(1));
        mlir::Value slice = mlir::tensor::ExtractSliceOp::create(b, op->getLoc(), tileType, fullSizeSource, offsets, sizes, strides);
        tileMapping.map(operand, slice);
    }

    // Every operand is now in tileMapping -- clone using it alone.
    mlir::Operation *cloned = b.clone(*op, tileMapping);

    // Fix the result type as clone() doesn't compute the correct result type for ops like seki.cast.
    // Ops are either SameOperandsAndResultType or preserves shape while changing element type (seki.cast), 
    // in which case we keep the original element type but adopt the tile-sized shape.
    if (op->hasTrait<mlir::OpTrait::SameOperandsAndResultType>()) {
        cloned->getResult(0).setType(cloned->getOperand(0).getType());
    } else {
        auto origResultType = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
        auto newOperandType = mlir::cast<mlir::RankedTensorType>(cloned->getOperand(0).getType());
        // The assert catches a contract violation early instead of silently emitting wrong IR.
        assert(newOperandType.getShape() == origResultType.getShape() &&
               "SekiEpilogueFusableOpInterface contract violated: op is not shape-preserving");
        auto newResultType = mlir::RankedTensorType::get(newOperandType.getShape(),
                                                          origResultType.getElementType());
        cloned->getResult(0).setType(newResultType);
    }

    tileMapping.map(op->getResult(0), cloned->getResult(0));
    return cloned;
}

// uninlineExtraProducers find ops in a fused_computation that has not been tiled, and find out the producer
// of the op deliberately not rebuilt at tile granularity. outerMapping maps an in-region op to a clone of 
// the same op outside of where the tiling loop will go.
// For example, after EpilogueFusionPattern, a bias-add group looks like:
//   %0 = seki.fused_computation(%A, %B, %C, %bias :
//        tensor<256x512xbf16>, tensor<512x256xbf16>, tensor<256x256xf32>, tensor<256xf32>) -> tensor<256x256xf32> {
//   ^bb0(%arg3: tensor<256x512xbf16>, %arg4: tensor<512x256xbf16>, %arg5: tensor<256x256xf32>, %arg6: tensor<256xf32>):
//       %t  = seki.matmul ins(%arg3, %arg4) outs(%arg5) -> tensor<256x256xf32>
//       %bb = seki.broadcast %arg6 broadcast_dims = [1] : tensor<256xf32> -> tensor<256x256xf32>
//       %r  = seki.ew_binary<add> %t, %bb : tensor<256x256xf32>
//       seki.yield %r
//   }
// getFusedComputationMainChain returns [matmul, add], broadcast is never visited, since it is not consumed
// by anything on the matmul -> add path. Calling uninlineExtraProducers(b, op, [matmul, add], outerMapping)
// does the following:
void uninlineExtraProducers(mlir::OpBuilder &b, FusedComputationOp op, llvm::ArrayRef<mlir::Operation *> mainChain, 
                            mlir::IRMapping &outerMapping) {
    mlir::Block &body = op.getBody().front();

    // Step 1: seed outerMapping with the block arg -> real-outer-input pairs positionally:
    //   %arg3 -> %A, %arg4 -> %B, %arg5 -> %C, %arg6 -> %bias
    for (auto [blockArg, outerInput] : llvm::zip(body.getArguments(), op.getInputs()))
        outerMapping.map(blockArg, outerInput);

    // Step 2: walk the body in order, skipping anything in mainChiain.
    // body.without_terminator() = [matmul, broadcast, add] in this example.
    //   - matmul: IS in mainChain -- skip (matmul tiling handles it).
    //   - broadcast: NOT in mainChain -- it's an extra-producer. Clone it
    //     using outerMapping: its operand %arg6 resolves to %bias, so the
    //     clone becomes:
    //         %bb_outer = seki.broadcast %bias broadcast_dims = [1]
    //                     : tensor<256xf32> -> tensor<256x256xf32>
    //     emitted at the current insertion point (outside/before wherever
    //     the loop will go). Register %bb (original) -> %bb_outer (clone)
    //     into outerMapping.
    //   - add: IS in mainChain -- skip (Step 3/rebuildMainChainOpAtTile
    //     handles it, later, inside the loop).
    // End state: outerMapping now holds the four block-arg seedings PLUS
    // %bb -> %bb_outer. When rebuildMainChainOpAtTile later processes
    // `add` for some M-tile and finds its %bb operand unmapped in
    // tileMapping, it looks it up here, finds %bb_outer (the full-size,
    // already-cloned broadcast), and slices THAT -- never touching the
    // original broadcast op again, and never needing to know anything
    // about broadcast_dims semantics at tiling time.
    llvm::SmallPtrSet<mlir::Operation *, 8> mainChainSet(mainChain.begin(),
                                                         mainChain.end());
    for (mlir::Operation &bodyOp : body.without_terminator()) {
        if (mainChainSet.contains(&bodyOp))
            continue;
        // For each operand of bodyOp, which is broadasct in this case,
        // clone() checks whether outerMapping has an entry for it.
        // If so, the clone's corresponding operand becomes the mapped
        // value instead of the original.
        // Hence, %arg6 -> %bias, so b.clone() produces a new op whose operand
        // is %bias instead of %arg6.
        // %bb_outer = seki.broadcast %bias broadcast_dims = [1] : tensor<256xf32> ->
        //   tensor<256x256xf32>
        mlir::Operation *cloned = b.clone(bodyOp, outerMapping);
        // outerMapping.map(%bb, %bb_outer) to register the output side of the substitution.
        // For the benefit of whatever consumes %bb later.
        outerMapping.map(bodyOp.getResult(0), cloned->getResult(0));
    }
    // After rebuildMainChainOpAtTile is run, the broadcast computation happens outside the scf.for loop,
    // with the slicing of broadcast happening inside the scf.for loop, once per tile.
    // E.g. func.func @matmul_bias_add_256(%A: tensor<256x512xbf16>, %B: tensor<512x256xbf16>,
    //                                     %C: tensor<256x256xf32>, %bias: tensor<256xf32>) -> tensor<256x256xf32> {
    //   // uninlineExtraProducers's output: one broadcast, computed once, outside/before the scf.for loop.
    //   %bb_outer = seki.broadcast %bias broadcast_dims = [1] : tensor<256xf32> -> tensor<256x256xf32>
    //   %result = scf.for %m = %c0 to %c256 step %c128 iter_args(%acc = %C) -> tensor<256x256xf32> {
    //     // tileMapping is empty at the start of every iter.
    //     %A_tile = tensor.extract_slice %A[%m, 0] [128, 512] [1, 1] : tensor<256x512xbf16> to tensor<128x512xbf16>
    //     %C_tile = tensor.extract_slice %acc[%m, 0] [128, 256] [1, 1] : tensor<256x256xf32> to tensor<128x256xf32>
    //     %t_tile = seki.matmul ins(%A_tile, %B : tensor<128x512xbf16>, tensor<512x256xbf16>)
    //                           outs(%C_tile : tensor<128x256xf32>) -> tensor<128x256xf32>
    //     // Since %bb is not in tileMapping, look up outerMapping  -> %bb_outer (full 256x256). Slice it here
    //     %bb_tile = tensor.extract_slice %bb_outer[%m, 0] [128, 256] [1, 1] : tensor<256x256xf32> into tensor<128x256xf32>
    //     %r_tile = seki.ew_binary<add> %t_tile, %bb_tile : tensor<128x256xf32>
    //     %inserted = tensor.insert_slice %r_tile into %acc[%m, 0] [128, 256] [1, 1] : tensor<128x256xf32> into tensor<256x256xf32>
    //     scf.yied %inserted : tensor<256x256xf32>
    //   }
    //   return %result: tensor<256x256xf32>
    // }
}

} // namespace mlir::seki
