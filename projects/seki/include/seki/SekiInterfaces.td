#ifndef SEKI_INTERFACES_TD
#define SEKI_INTERFACES_TD

include "mlir/IR/OpBase.td"

def SekiTileableOpInterface : OpInterface<"SekiTileableOpInterface"> {
    let description = [{
        Ops implementing this interface are the ones --seki-tile-ops is responsible for tiling
        via TilingInteface + tileUsing SCF.

        getTileSizes lets each op answer "what tile sizes should I be tiled with" for itself.
        E.g. [M, K] for matmul-family ops, [S_q] only for seki.softmax (S_k is never tiled).
        This keeps --seki-til-ops fully generic.
    }];
    let cppNamespace = "::mlir::seki";
    let methods = [
        InterfaceMethod<"Tile sizes for this op's own iteration domain, given the hardware's capabilities.",
                        "::llvm::FailureOr<::llvm::SmallVector<::mlir::OpFoldResult>>", "getTileSizes",
                        (ins "::mlir::OpBuilder &":$b, "::mlir::seki::SekiTargetInfo &":$info)>,
    ];
}

def SekiEwFnOpInterface : OpInterface<"SekiEwFnOpInterface"> {
    let description = [{
        Interface implemented by seki elementwise ops that carry a fn enum attribute (ew_unary, ew_binary).
        Allows passes to uniformly detect any elementwise op without switching.
    }];
    let cppNamespace = "::mlir::seki";
    let methods = [
        InterfaceMethod<
            "Return the function attribute (UnaryFnAttr or BinaryFnAttr)",
            "::mlir::Attribute",
            "getEwFn",
            (ins),
            [{}],
            [{ return $_op.getFnAttr(); }]
        >,
    ];
}

def SekiEpilogueFusableOpInterface : OpInterface<"SekiEpilogueFusableOpInterface"> {
    let description = [{
        Maker interface with no required methods. Ops implementing this interface may be
        absorbed by SekiFuseOpsPass's epilogue fusion pattern into a seki.fused_computation region,
        provided they have a single result and exactly one operand by seki.matmul or an
        existing seki.fused_computation (all other operands become new group inputs).
        Mutually exclusive with SekiFusionSeedOpInterface.
        Contract for implementors: the op must be shape-preserving with respect to whichever operand
        is the "chain" value (the output tensor shape must exactly match that operand's shape; element
        type may differ, as with seki.cast). This is required by --seki-tile-ops's region-tiling step,
        which rebuilds each main-chain op at a smaller tile size by cloning it onto an already-tile-sized
        operand and recomputing its result type from operand's shape.
    }];
    let cppNamespace = "::mlir::seki";
}

def SekiFusionSeedOpInterface : OpInterface<"SekiFusionSeedOpInterface"> {
    let description = [{
        Marker interface with no required methods. Ops implementing this interface may become the first body
        op (the "seed") of a brand-new seki.fused_computation region, i.e. SekiFuseOpsPass's epilogue fusion
        pattern may root a new group at this op, absorbing whatever SekiEpilogueFusableOpInterface ops consume
        its result.
        Deliberately separate from SekiTileableOpInterface: every seed also needs to be standalone-tileable, but
        not every standalone-tileable op is a valid seed. Ops like seki.ew_unary/ew_binary are tileable on their
        own but must never seed a new group, they only grow an existing group via SekiEpilogueFusableOpInterface.
        An op must implement at most one of SekiFusionSeedOpInterface or SekiEpilogueFusableOpInterface, never both.
    }];
    let cppNamespace = "::mlir::seki";
}
def SekiExecUnitOpInterface : OpInterface<"SekiExecUnitOpInterface"> {
    let description = [{
        Interface implemented by all seki ops that require specific hardware execution units.
        Returns all units the op needs, every listed unit must be present on the target for op to be legal.
        Allows passes to query this interface to validate model-hardware compatability.
    }];
    let cppNamespace = "::mlir::seki";
    let methods = [
        InterfaceMethod<
            "Hardware execution units this op requires, all of them must be present on the target",
            "::llvm::SmallVector<::mlir::seki_hw::HardwareUnit>",
            "getRequiredUnits",
            (ins)
        >,
    ];
}

#endif // SEKI_INTERFACES_TD
