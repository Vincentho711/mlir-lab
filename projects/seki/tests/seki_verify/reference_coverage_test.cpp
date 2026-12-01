// Every registered seki op has executable reference semantics: it implements
// SekiReferenceLoweringOpInterface, or it is on the allowlist below.

#include "seki/SekiDialect.h"
#include "seki/SekiOps.h"
#include "seki_verify/SekiReferenceLoweringOpInterface.h"

#include "mlir/IR/MLIRContext.h"
#include "llvm/ADT/StringSet.h"
#include "gtest/gtest.h"

namespace {

// seki.yield is consumed by seki.fused_computation's reference lowering (it inlines its region).
const llvm::StringSet<> kAllowlist = {"seki.yield"};

TEST(ReferenceCoverageTest, EverySekiOpHasAReferenceLowering) {
    mlir::MLIRContext ctx;
    mlir::Dialect *seki = ctx.getOrLoadDialect<mlir::seki::SekiDialect>();

    int numOps = 0;
    for (mlir::RegisteredOperationName name : ctx.getRegisteredOperations()) {
        if (&name.getDialect() != seki)
            continue;
        ++numOps;
        bool implemented = name.hasInterface<mlir::seki_verify::SekiReferenceLoweringOpInterface>();
        if (kAllowlist.contains(name.getStringRef()))
            EXPECT_FALSE(implemented) << name.getStringRef().str() << " implements the interface; drop it from the allowlist";
        else
            EXPECT_TRUE(implemented) << name.getStringRef().str()
                                     << " has no reference lowering (implement SekiReferenceLoweringOpInterface)";
    }
    EXPECT_GT(numOps, 0);
}

TEST(ReferenceCoverageTest, AllowlistNamesRegisteredOps) {
    mlir::MLIRContext ctx;
    ctx.getOrLoadDialect<mlir::seki::SekiDialect>();
    for (const auto &entry : kAllowlist)
        EXPECT_TRUE(mlir::RegisteredOperationName::lookup(entry.getKey(), &ctx).has_value())
            << entry.getKey().str() << " is not a registered op";
}

} // namespace
