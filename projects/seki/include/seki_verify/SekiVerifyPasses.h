#ifndef SEKI_VERIFY_SEKI_VERIFY_PASSES_H
#define SEKI_VERIFY_SEKI_VERIFY_PASSES_H

#include "mlir/Pass/Pass.h"

namespace mlir::seki_verify {
#define GEN_PASS_DECL
#define GEN_PASS_REGISTRATION
#include "seki_verify/SekiVerifyPasses.h.inc"
} // namespace mlir::seki_verify

#endif // SEKI_VERIFY_SEKI_VERIFY_PASSES_H
