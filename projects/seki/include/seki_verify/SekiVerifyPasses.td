#ifndef SEKI_VERIFY_PASSES_TD
#define SEKI_VERIFY_PASSES_TD

include "mlir/Pass/PassBase.td"

def SekiLowerToReferencePass : Pass<"seki-lower-to-reference", "::mlir::ModuleOp"> {
    let summary = "Replace every op implementing SekiReferenceLoweringOpInterface by its reference computation";
    let description = [{
        Lowers each op that implements SekiReferenceLoweringOpInterface to the upstream ops its
        lowerToReference hook builds, using dialect conversion with a TypeConverter (identity for
        now). The result can be lowered to CPU code and executed as the reference of a
        differential test. Fails with a diagnostic on any seki / seki_hw op without the interface
        (a terminator of an op that implements it is consumed by that op's lowering).
    }];
    let options = [
        Option<"poisonAsNan", "poison-as-nan", "bool", /*default=*/"true",
               "Replace float ub.poison (including tensor.pad poison pad values) by NaN so poison leaks are detectable">,
    ];
    let dependentDialects = [
        "::mlir::arith::ArithDialect",
        "::mlir::math::MathDialect",
        "::mlir::scf::SCFDialect",
        "::mlir::tensor::TensorDialect",
    ];
}

#endif // SEKI_VERIFY_PASSES_TD
