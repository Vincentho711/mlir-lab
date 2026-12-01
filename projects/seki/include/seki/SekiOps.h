#ifndef SEKI_OPS_H
#define SEKI_OPS_H
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "seki/SekiDialect.h"
#include "seki/SekiAttrs.h"
#include "seki/SekiInterfaces.h"
#include "seki_verify/SekiReferenceLoweringOpInterface.h"
#define GET_OP_CLASSES // Emit the full class definition
#include "seki/SekiOps.h.inc"
#endif // SEKI_OPS_H
