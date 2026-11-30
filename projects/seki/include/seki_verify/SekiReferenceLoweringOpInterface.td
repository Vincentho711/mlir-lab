#ifndef SEKI_REFERENCE_LOWERING_OP_INTERFACE_TD
#define SEKI_REFERENCE_LOWERING_OP_INTERFACE_TD

include "mlir/IR/OpBase.td"

def SekiReferenceLoweringOpInterface : OpInterface<"SekiReferenceLoweringOpInterface"> {
    let description = [{
        The op's normative, executable semantics. lowerToReference builds ops from upstream
        dialects (scf, tensor, arith, math) that compute the op's results, and returns the
        replacement values. `operands` are the op's operands after type conversion (identity for
        tensors; tile / vec types map to tensors for the seki_hw emulation), so the op's own
        operand accessors must not be used for values. Attributes and result types are read from
        the op. --seki-lower-to-reference applies it to every op that implements it.

        Dialect-neutral: seki ops implement it now, seki_hw ops from Phase 24.
    }];
    let cppNamespace = "::mlir::seki_verify";
    let methods = [
        InterfaceMethod<
            "Build the op's reference computation at `b`'s insertion point; return the values that replace its results.",
            "::llvm::FailureOr<::llvm::SmallVector<::mlir::Value>>", "lowerToReference",
            (ins "::mlir::OpBuilder &":$b, "::mlir::ValueRange":$operands)>,
    ];
}

#endif // SEKI_REFERENCE_LOWERING_OP_INTERFACE_TD
