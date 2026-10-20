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
        // EpilogueFusionPattern only ever builds a strict linear chain: every
        // main-chain value is consumed exactly once in-body. If this ever
        // fails, e.g. a future op consuming the same chain value twice, or
        // a fusion heuristic that allows a diamond-shaped body, fail loudly
        // here rather than silently truncating the chain and misclassifying
        // the remainder as extra-producers.
        assert(chainValue.hasOneUse() &&
               "FusedComputationOp body is not a linear chain: chain value has "
               "more than one use");
        mlir::Operation *consumer = *chainValue.getUsers().begin();
        if (mlir::isa<YieldOp>(consumer))
            break; // reached the end of the chain
        chain.push_back(consumer);
        cur = consumer;
    }
    return chain;
}

// Materialise the tile-sized instance of `op` at the tile described by (offsets, sizes).
mlir::Operation *materialiseMainChainOpAtTile(mlir::OpBuilder &b, mlir::Operation *op,
                                              mlir::IRMapping &tileMapping, llvm::ArrayRef<mlir::OpFoldResult> offsets,
                                              llvm::ArrayRef<mlir::OpFoldResult> sizes) {
    llvm::SmallVector<mlir::OpFoldResult> strides(offsets.size(), b.getIndexAttr(1));

    // Lazily resolve any operand not already tile-sized this iteration by slicing its on (full-size, in-region) value directly.
    for (mlir::Value operand : op->getOperands()) {
        if (tileMapping.lookupOrNull(operand))
            continue; // already materialised earlier in this same tile iteration

        auto fullType = mlir::cast<mlir::RankedTensorType>(operand.getType());
        auto tileType = mlir::cast<mlir::RankedTensorType>(mlir::tensor::ExtractSliceOp::inferResultType(fullType, sizes));
        mlir::Value slice = mlir::tensor::ExtractSliceOp::create(b, op->getLoc(), tileType, operand, offsets, sizes, strides);
        tileMapping.map(operand, slice);
    }

    // Every operand is now in tileMapping, clone using it alone.
    mlir::Operation *cloned = b.clone(*op, tileMapping);

    // Fix the result type as clone() doesn't compute the correct result type for ops like seki.cast.
    // Derive the tile shape directly from (offsets, sizes), pair with the op's own original element type.
    auto origResultType = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    auto tileShapeType = mlir::cast<mlir::RankedTensorType>(mlir::tensor::ExtractSliceOp::inferResultType(origResultType, sizes));
    auto newResultType = mlir::RankedTensorType::get(tileShapeType.getShape(), origResultType.getElementType());
    cloned->getResult(0).setType(newResultType);

    tileMapping.map(op->getResult(0), cloned->getResult(0));
    return cloned;
}

} // namespace mlir::seki
