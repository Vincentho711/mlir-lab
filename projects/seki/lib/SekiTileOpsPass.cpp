#include "seki/SekiPasses.h"
#include "seki/SekiTargetInfo.h"
#include "seki/SekiOps.h"
#include "seki/SekiTilingPatterns.h"
#include "seki/SekiFusedRegionTiling.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define GEN_PASS_DEF_SEKITILEOPSPASS
#include "seki/SekiPasses.h.inc"

namespace {

struct SekiTileOpsPass : impl::SekiTileOpsPassBase<SekiTileOpsPass> {
    using SekiTileOpsPassBase::SekiTileOpsPassBase;

    void runOnOperation() override {
        mlir::ModuleOp mod = getOperation();
        if (!mod->getAttrOfType<mlir::seki::SekiTargetAttr>("seki.target"))
            return;
        mlir::seki::SekiTargetInfo info(mod);
        if (!info.hasMACArray())
            return;
        // Collect all ops that support tiling.
        llvm::SmallVector<mlir::TilingInterface> toTile;
        mod.walk([&](mlir::Operation *op) {
            if (mlir::isa<mlir::seki::SekiTileableOpInterface>(op) && !op->getParentOfType<mlir::seki::FusedComputationOp>())
                toTile.push_back(mlir::cast<mlir::TilingInterface>(op));
        });

        mlir::IRRewriter rewriter(&getContext());
        for (mlir::TilingInterface op : toTile) {
            // Tile sizes mirror the iteration domain: [M, K] for seki.matmul.
            // [batch, M, K] for seki.batch_matmul.
            auto tileSizesOrErr = mlir::cast<mlir::seki::SekiTileableOpInterface>(op.getOperation()).getTileSizes(rewriter, info);
            if (mlir::failed(tileSizesOrErr)) {
                signalPassFailure();
                return;
            }
            llvm::SmallVector<mlir::OpFoldResult> tileSizes = *tileSizesOrErr;

            mlir::scf::SCFTilingOptions options;
            options.setTileSizes(tileSizes);

            rewriter.setInsertionPoint(op);
            mlir::FailureOr<mlir::scf::SCFTilingResult> tilingResult =
                mlir::scf::tileUsingSCF(rewriter, op, options);
            if (mlir::failed(tilingResult)) {
                op.getOperation()->emitError("failed to tile");
                signalPassFailure();
                return;
            }
            rewriter.replaceOp(op, tilingResult->replacements);
        }

        // Collect and tile every fused_computation group
        llvm::SmallVector<mlir::seki::FusedComputationOp> toTileFused;
        mod.walk([&](mlir::seki::FusedComputationOp op) { toTileFused.push_back(op); });

        for (mlir::seki::FusedComputationOp op : toTileFused) {
            if (mlir::failed(mlir::seki::tileFusedComputationOp(rewriter, op, info))) {
                op.emitError("failed to tile fused computation");
                signalPassFailure();
                return;
            }
        }

        // Commute any extract_slice(cast(A)) patterns tiling just introduced
        // into cast(extract_slice(A)).
        mlir::RewritePatternSet patterns(&getContext());
        mlir::seki::populateCastCommutationPatterns(patterns);
        if (mlir::failed(mlir::applyPatternsGreedily(mod, std::move(patterns))))
            signalPassFailure();
    }
};
} // namespace
