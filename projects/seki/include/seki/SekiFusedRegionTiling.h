#ifndef SEKI_FUSED_REGION_TILING_H
#define SEKI_FUSED_REGION_TILING_H
#include "mlir/IR/PatternMatch.h"

namespace mlir::seki {
class FusedComputationOp;
// Reports the ordered main-chain sequence inside `op`'s body, from the seed
// (e.g. a seki.matmul) to the final op feeding seki.yield.
// Discovered by walking forward from the seed, which is always the body's first op
// by construction in EpilogueFusionPattern.
llvm::SmallVector<mlir::Operation *> getFusedComputationMainChain(FusedComputationOp op);

mlir::Operation *rebuildMainChainOpAtTile(mlir::OpBuilder &b, mlir::Operation *op,
                                          mlir::IRMapping &outerMapping,
                                          mlir::IRMapping &tileMapping,
                                          llvm::ArrayRef<mlir::OpFoldResult> offsets,
                                          llvm::ArrayRef<mlir::OpFoldResult> sizes);

// Clones every extra-producer op in `op`'s body (everything not part of `mainChain`) once,
// to the insertion point current on `b`, consuming the group's real outer inputs instead of
// region's blcok arguments. Populates `outerMapping` with both the block-arg -> outer-input
// seeding and each cloned extra-producer's original result -> clone-result entry.
void uninlineExtraProducers(mlir::OpBuilder &b, FusedComputationOp op, llvm::ArrayRef<mlir::Operation *> mainChain,
                            mlir::IRMapping &outerMapping);
} // mlir::seki
#endif
