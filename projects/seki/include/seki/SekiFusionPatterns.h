#ifndef SEKI_FUSION_PATTERNS_H
#define SEKI_FUSION_PATTERNS_H
#include "mlir/IR/PatternMatch.h"

namespace mlir::seki {
void populateTransposeMatmulFusionPatterns(mlir::RewritePatternSet &patterns);
void populateEpilogueFusionPatterns(mlir::RewritePatternSet &patterns);
void populateSoftmaxFusionPatterns(mlir::RewritePatternSet &patterns);
} // namespace mlir::seki
#endif
