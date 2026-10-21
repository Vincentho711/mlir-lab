#ifndef SEKI_FUSED_REGION_TILING_H
#define SEKI_FUSED_REGION_TILING_H
#include "SekiTilingPatterns.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::seki {
class FusedComputationOp;
class SekiTargetInfo;
// Reports the ordered main-chain sequence inside `op`'s body, from the seed
// (e.g. a seki.matmul) to the final op feeding seki.yield.
// Discovered by walking forward from the seed, which is always the body's first op
// by construction in EpilogueFusionPattern.
llvm::SmallVector<mlir::Operation *> getFusedComputationMainChain(FusedComputationOp op);

// Materialises the tile-sized instance of `op` (a main-chain op from inside a fused_computation body) at the tile
// described by (offsets, sizes). Any operand not present in `tileMapping` is resolved by slicing the operand's
// own current value directly. Both earlier main-chain results and extra-producer/block-arg values are ordinary in
// region values.
mlir::Operation *materialiseMainChainOpAtTile(mlir::OpBuilder &b, mlir::Operation *op,
                                              mlir::IRMapping &tileMapping,
                                              llvm::ArrayRef<mlir::OpFoldResult> offsets,
                                              llvm::ArrayRef<mlir::OpFoldResult> sizes);

// Tiles `op`'s seed over its full iteration domain, splices the rest of the main chain into resulting loop
// body once the seed's tile is fully formed.
mlir::LogicalResult tileFusedComputationOp(mlir::RewriterBase &rewriter, FusedComputationOp op, SekiTargetInfo &info);

} // mlir::seki
#endif
