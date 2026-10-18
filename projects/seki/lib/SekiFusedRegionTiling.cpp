#include "seki/SekiFusedRegionTiling.h"
#include "seki/SekiOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir::seki {

llvm::SmallVector<mlir::Operation *> getFusedComputationMainChain(FusedComputationOp op) {
    mlir::Block &body = op.getBody().front();
    // seki.yield's single operand is the chain's final, most-downstream value.
    mlir::Value cur = mlir::cast<YieldOp>(body.getTerminator()).getValue();

    llvm::SmallVector<mlir::Operation *> chain;
    while (mlir::Operation *def = cur.getDefiningOp()) {
        // Safety: we should never walk past this block's own boundary.
        if (def->getBlock() != &body)
            break;
        chain.push_back(def);

        // Find the operand that continues the chain backward; defined within the same block,
        // with exactly one use. If none qualifies, `def` is the seed and the walk stops here.
        mlir::Value nextChainValue;
        for (mlir::Value operand : def->getOperands()) {
            mlir::Operation *operandDef = operand.getDefiningOp();
            if (operandDef && operandDef->getBlock() == &body && operand.hasOneUse()) {
                nextChainValue = operand;
                break;
            }
        }
        if (!nextChainValue)
            break;
        cur = nextChainValue;
    }
    // We walked from the end (yield's operand) to the start (the seed, e.g. seki.matmul).
    // Reverse so chain.front() is the seed and chain.back() is the final pre-yield op. 
    std::reverse(chain.begin(), chain.end());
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

} // namespace mlir::seki
