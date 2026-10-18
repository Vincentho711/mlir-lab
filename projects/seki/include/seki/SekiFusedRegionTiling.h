#ifndef SEKI_FUSED_REGION_TILING_H
#define SEKI_FUSED_REGION_TILING_H
#include "mlir/IR/PatternMatch.h"

namespace mlir::seki {
class FusedComputationOp;
// Reports the ordered main-chain sequence inside `op`'s body, from the seed
// (e.g. a seki.matmul) to the final op feeding seki.yield.
// Discovered by walking backward from the yield.
llvm::SmallVector<mlir::Operation *> getFusedComputationMainChain(FusedComputationOp op);

mlir::Operation *rebuildMainChainOpAtTile(mlir::OpBuilder &b, mlir::Operation *op,
                                          mlir::IRMapping &outerMapping,
                                          mlir::IRMapping &tileMapping,
                                          llvm::ArrayRef<mlir::OpFoldResult> offsets,
                                          llvm::ArrayRef<mlir::OpFoldResult> sizes);
} // mlir::seki
#endif
