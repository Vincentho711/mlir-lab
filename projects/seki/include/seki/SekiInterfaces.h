#ifndef SEKI_INTERFACES_H
#define SEKI_INTERFACES_H

#include "mlir/IR/OpDefinition.h"
#include "seki/SekiDialect.h"
#include "seki_hw/SekiHwAttrs.h"

namespace mlir::seki {
class SekiTargetInfo;
}

#include "seki/SekiInterfaces.h.inc"

#endif // SEKI_INTERFACES_H
