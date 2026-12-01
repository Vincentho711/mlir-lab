#include "seki_verify/SekiReferenceLoweringOpInterface.h"
#include "seki_verify/SekiVerifyPasses.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::seki_verify {
#define GEN_PASS_DEF_SEKILOWERTOREFERENCEPASS
#include "seki_verify/SekiVerifyPasses.h.inc"
} // namespace mlir::seki_verify

namespace {

using mlir::seki_verify::SekiReferenceLoweringOpInterface;

/// The one pattern of the pass: replaces any op by what its lowerToReference hook builds.
struct LowerToReferencePattern
    : mlir::OpInterfaceConversionPattern<SekiReferenceLoweringOpInterface> {
    LowerToReferencePattern(const mlir::TypeConverter &typeConverter, mlir::MLIRContext *ctx)
        : Base(typeConverter, ctx) {
        // A hook may build ops that implement the interface (seki.fused_computation inlines its region);
        // the driver then applies this pattern to them while it is still applying it to the parent.
        setHasBoundedRewriteRecursion();
    }

    mlir::LogicalResult matchAndRewrite(SekiReferenceLoweringOpInterface op, llvm::ArrayRef<mlir::Value> operands,
                                        mlir::ConversionPatternRewriter &rewriter) const override {
        llvm::FailureOr<llvm::SmallVector<mlir::Value>> results = op.lowerToReference(rewriter, operands);
        if (mlir::failed(results))
            return rewriter.notifyMatchFailure(op, "lowerToReference failed");
        rewriter.replaceOp(op, *results);
        return mlir::success();
    }
};

bool isSekiDialectOp(mlir::Operation *op) {
    llvm::StringRef ns = op->getName().getDialectNamespace();
    return ns == "seki" || ns == "seki_hw";
}

/// A terminator of an op that implements the interface, e.g. seki.yield in seki.fused_computation,
/// is consumed by its parent's lowering and needs no reference of its own.
bool isConsumedByParent(mlir::Operation *op) {
    return op->hasTrait<mlir::OpTrait::IsTerminator>() &&
           mlir::isa_and_nonnull<SekiReferenceLoweringOpInterface>(op->getParentOp());
}

/// V2 policy: float poison becomes NaN, so a poison value that reaches a result shows up as a NaN leak.
void replaceFloatPoisonByNan(mlir::ModuleOp module) {
    module.walk([](mlir::ub::PoisonOp poison) {
        mlir::Type type = poison.getType();
        auto floatType = mlir::dyn_cast<mlir::FloatType>(mlir::getElementTypeOrSelf(type));
        if (!floatType)
            return;
        llvm::APFloat nan = llvm::APFloat::getQNaN(floatType.getFloatSemantics());
        mlir::TypedAttr value;
        if (auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(type)) {
            if (!tensorType.hasStaticShape())
                return;
            value = mlir::DenseElementsAttr::get(tensorType, nan);
        } else if (type == floatType) {
            value = mlir::FloatAttr::get(floatType, nan);
        } else {
            return;
        }
        mlir::OpBuilder b(poison);
        poison.replaceAllUsesWith(mlir::arith::ConstantOp::create(b, poison.getLoc(), value).getResult());
        poison.erase();
    });
}

struct SekiLowerToReferencePass
    : mlir::seki_verify::impl::SekiLowerToReferencePassBase<SekiLowerToReferencePass> {
    using SekiLowerToReferencePassBase::SekiLowerToReferencePassBase;

    void runOnOperation() override {
        mlir::ModuleOp module = getOperation();
        mlir::MLIRContext *ctx = &getContext();

        bool missing = false;
        module.walk([&](mlir::Operation *op) {
            // Add !isSekiHwDialectOp(op) here when SekiHwDialectOp reference lowering is supported.
            // isConsumedByParetnt(op) excludes terminator like seki.yield.
            if (!isSekiDialectOp(op) || mlir::isa<SekiReferenceLoweringOpInterface>(op) || isConsumedByParent(op))
                return;
            op->emitOpError("has no reference lowering (does not implement SekiReferenceLoweringOpInterface)");
            missing = true;
        });
        if (missing)
            return signalPassFailure();

        // Option of SekiLowerToRefernence to corrupt float with poison (NaN), defaults to true.
        if (poisonAsNan)
            replaceFloatPoisonByNan(module);

        // Simply returns the input type as the output type because SekiLowerToReference is a verification pass, so
        // it doesn't chnge type when IR passes through. 
        mlir::TypeConverter typeConverter;
        typeConverter.addConversion([](mlir::Type type) { return type; });

        // For all the remaining operations not defined (a.k.a unknown ops), mark them to be legal to be converted if
        // and only if the op implements `SekiReferenceLoweringOpInterface`, so they can be lowered.
        mlir::ConversionTarget target(*ctx);
        target.markUnknownOpDynamicallyLegal(
            [](mlir::Operation *op) { return !mlir::isa<SekiReferenceLoweringOpInterface>(op); });

        // Register lowering or conversion patterns to the pattern set.
        mlir::RewritePatternSet patterns(ctx);
        patterns.add<LowerToReferencePattern>(typeConverter, ctx);
        if (mlir::failed(mlir::applyPartialConversion(module, target, std::move(patterns))))
            signalPassFailure();
    }
};

} // namespace
