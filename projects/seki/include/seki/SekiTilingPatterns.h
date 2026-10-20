#ifndef SEKI_TILING_PATTERNS_H
#define SEKI_TILING_PATTERNS_H
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/TilingInterface.h"


namespace mlir::seki {
class SekiTargetInfo;

// Returns `op`'s tile sizes mirroring its own iteration domain.
// E.g. [M, K] for seki.matmul, [batch, M, K] for seki.batch_matmul.
// Shared by SekiTileOpsPass (standalone seed tiling) and tileFusedComputationOp (region tiling).
llvm::SmallVector<mlir::OpFoldResult> getSekiTileSizes(mlir::OpBuilder &b, mlir::TilingInterface op,
                                                       SekiTargetInfo &info);

void populateCastCommutationPatterns(mlir::RewritePatternSet &patterns);
} // namespace mlir::seki
#endif
