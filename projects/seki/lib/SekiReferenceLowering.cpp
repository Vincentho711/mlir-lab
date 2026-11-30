// Reference lowerings of the seki ops (SekiReferenceLoweringOpInterface): each op's normative,
// executable semantics.
//
// Every op is evaluated element by element, like a reference interpreter: an scf.for nest walks the
// result's index space in row-major order, reads operand elements with tensor.extract, computes the
// element with scalar arith / math ops and writes it with tensor.insert into the result, which the
// loops carry as iter_args (one-shot bufferization keeps that in place). No linalg op is used, so the
// reference shares no indexing maps or reduction order with the passes it checks. Reductions run
// sequentially from index 0, so results are bit-reproducible.
//
// Numerics (they follow torch / upstream arith and ISA D3b, D17, D21):
// - matmul / batch_matmul accumulate in f32 (or the widest operand type if wider) starting from C,
//   sequentially over k, and narrow once at the end to C's element type.
// - reduce and softmax combine in the element type; sum starts from -0.0, max from -inf, min from +inf.
//   max / min are arith.maximumf / minimumf (NaN-propagating, -0 < +0).
// - Float narrowing is arith.truncf (round to nearest even).

#include "seki/SekiOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"

namespace mlir::seki {

namespace {

using Indices = llvm::SmallVector<mlir::Value>;
using ElementFn = llvm::function_ref<mlir::Value(mlir::OpBuilder &, mlir::Location, mlir::ValueRange ivs)>;
using FoldFn = llvm::function_ref<mlir::Value(mlir::OpBuilder &, mlir::Location, mlir::Value iv, mlir::Value acc)>;
using NestBodyFn =
    llvm::function_ref<mlir::Value(mlir::OpBuilder &, mlir::Location, mlir::ValueRange ivs, mlir::Value dest)>;

//===----------------------------------------------------------------------===//
// Loop-nest builders shared by all ops
//===----------------------------------------------------------------------===//

mlir::Value indexConst(mlir::OpBuilder &b, mlir::Location loc, int64_t v) {
    return mlir::arith::ConstantIndexOp::create(b, loc, v);
}

/// The extents of `tensor` as index values (tensor.dim for dynamic dims).
Indices getExtents(mlir::OpBuilder &b, mlir::Location loc, mlir::Value tensor) {
    auto type = mlir::cast<mlir::RankedTensorType>(tensor.getType());
    Indices extents;
    for (auto [d, size] : llvm::enumerate(type.getShape()))
        extents.push_back(mlir::ShapedType::isDynamic(size)
                              ? mlir::Value(mlir::tensor::DimOp::create(b, loc, tensor, d))
                              : indexConst(b, loc, size));
    return extents;
}

/// tensor.empty of `type` whose dynamic dims are taken from `extents` (one extent per dim).
mlir::Value buildEmpty(mlir::OpBuilder &b, mlir::Location loc, mlir::RankedTensorType type, mlir::ValueRange extents) {
    Indices dynamicSizes;
    for (auto [size, extent] : llvm::zip_equal(type.getShape(), extents))
        if (mlir::ShapedType::isDynamic(size))
            dynamicSizes.push_back(extent);
    return mlir::tensor::EmptyOp::create(b, loc, type, dynamicSizes);
}

/// Runs `body` at every point of [0, extents) in row-major order, threading `dest` through the nest as
/// an iter_arg; returns the final `dest`. Rank 0 (no extents) runs `body` once.
mlir::Value buildLoopNest(mlir::OpBuilder &b, mlir::Location loc, mlir::ValueRange extents, mlir::Value dest,
                          NestBodyFn body) {
    Indices lbs(extents.size(), indexConst(b, loc, 0)), steps(extents.size(), indexConst(b, loc, 1));
    mlir::scf::LoopNest nest = mlir::scf::buildLoopNest(
        b, loc, lbs, extents, steps, dest,
        [&](mlir::OpBuilder &nb, mlir::Location nloc, mlir::ValueRange ivs,
            mlir::ValueRange iterArgs) -> mlir::scf::ValueVector { return {body(nb, nloc, ivs, iterArgs[0])}; });
    return nest.results[0];
}

/// dest[ivs] = element(ivs) for every index of `dest` (whose extents are `extents`); returns the filled tensor.
mlir::Value buildTensor(mlir::OpBuilder &b, mlir::Location loc, mlir::Value dest, mlir::ValueRange extents,
                        ElementFn element) {
    return buildLoopNest(b, loc, extents, dest,
                         [&](mlir::OpBuilder &nb, mlir::Location nloc, mlir::ValueRange ivs, mlir::Value t) {
                             return mlir::tensor::InsertOp::create(nb, nloc, element(nb, nloc, ivs), t, ivs)
                                 .getResult();
                         });
}

/// Folds acc = combine(iv, acc) over iv = 0, 1, ..., extent - 1, starting from `init`.
mlir::Value buildFold(mlir::OpBuilder &b, mlir::Location loc, mlir::Value extent, mlir::Value init, FoldFn combine) {
    auto loop = mlir::scf::ForOp::create(
        b, loc, indexConst(b, loc, 0), extent, indexConst(b, loc, 1), mlir::ValueRange{init},
        [&](mlir::OpBuilder &nb, mlir::Location nloc, mlir::Value iv, mlir::ValueRange iterArgs) {
            mlir::scf::YieldOp::create(nb, nloc, combine(nb, nloc, iv, iterArgs[0]));
        });
    return loop.getResult(0);
}

/// result[ivs] = fn(inputs[ivs]...) over the shape of inputs[0], with result element type `resultElemType`.
mlir::Value buildElementwise(mlir::OpBuilder &b, mlir::Location loc, mlir::ValueRange inputs,
                             mlir::Type resultElemType,
                             llvm::function_ref<mlir::Value(mlir::OpBuilder &, mlir::Location, mlir::ValueRange)> fn) {
    auto inType = mlir::cast<mlir::RankedTensorType>(inputs[0].getType());
    Indices extents = getExtents(b, loc, inputs[0]);
    mlir::Value dest = buildEmpty(b, loc, inType.clone(resultElemType), extents);
    return buildTensor(b, loc, dest, extents, [&](mlir::OpBuilder &nb, mlir::Location nloc, mlir::ValueRange ivs) {
        Indices scalars;
        for (mlir::Value in : inputs)
            scalars.push_back(mlir::tensor::ExtractOp::create(nb, nloc, in, ivs));
        return fn(nb, nloc, scalars);
    });
}

//===----------------------------------------------------------------------===//
// Scalar helpers
//===----------------------------------------------------------------------===//

mlir::Value floatConst(mlir::OpBuilder &b, mlir::Location loc, mlir::Type type, const llvm::APFloat &v) {
    return mlir::arith::ConstantOp::create(b, loc, b.getFloatAttr(type, v));
}

const llvm::fltSemantics &semanticsOf(mlir::Type type) {
    return mlir::cast<mlir::FloatType>(type).getFloatSemantics();
}

mlir::Value negZero(mlir::OpBuilder &b, mlir::Location loc, mlir::Type type) {
    return floatConst(b, loc, type, llvm::APFloat::getZero(semanticsOf(type), /*Negative=*/true));
}

mlir::Value infinity(mlir::OpBuilder &b, mlir::Location loc, mlir::Type type, bool negative) {
    return floatConst(b, loc, type, llvm::APFloat::getInf(semanticsOf(type), negative));
}

/// Converts a scalar between float / signless integer types. Float narrowing rounds to nearest even;
/// integers are signed. Same-width floats (bf16 <-> f16) go through f32, which is exact.
mlir::Value convertScalar(mlir::OpBuilder &b, mlir::Location loc, mlir::Value x, mlir::Type to) {
    mlir::Type from = x.getType();
    if (from == to)
        return x;
    unsigned fromWidth = from.getIntOrFloatBitWidth(), toWidth = to.getIntOrFloatBitWidth();
    bool fromFloat = mlir::isa<mlir::FloatType>(from), toFloat = mlir::isa<mlir::FloatType>(to);
    if (fromFloat && toFloat) {
        if (fromWidth < toWidth)
            return mlir::arith::ExtFOp::create(b, loc, to, x);
        if (fromWidth > toWidth)
            return mlir::arith::TruncFOp::create(b, loc, to, x);
        return convertScalar(b, loc, convertScalar(b, loc, x, b.getF32Type()), to);
    }
    if (fromFloat)
        return mlir::arith::FPToSIOp::create(b, loc, to, x);
    if (toFloat)
        return mlir::arith::SIToFPOp::create(b, loc, to, x);
    if (fromWidth < toWidth)
        return mlir::arith::ExtSIOp::create(b, loc, to, x);
    return mlir::arith::TruncIOp::create(b, loc, to, x);
}

bool isConvertibleScalarType(mlir::Type type) {
    return mlir::isa<mlir::FloatType>(type) || type.isSignlessInteger();
}

mlir::Value applyUnary(mlir::OpBuilder &b, mlir::Location loc, UnaryFn fn, mlir::Value x) {
    switch (fn) {
    case UnaryFn::relu:
        return mlir::arith::MaximumFOp::create(b, loc, x, floatConst(b, loc, x.getType(),
                                                                     llvm::APFloat::getZero(semanticsOf(x.getType()))));
    case UnaryFn::exp:
        return mlir::math::ExpOp::create(b, loc, x);
    case UnaryFn::log:
        return mlir::math::LogOp::create(b, loc, x);
    case UnaryFn::neg:
        return mlir::arith::NegFOp::create(b, loc, x);
    case UnaryFn::abs:
        return mlir::math::AbsFOp::create(b, loc, x);
    }
    llvm_unreachable("unhandled UnaryFn");
}

mlir::Value applyBinary(mlir::OpBuilder &b, mlir::Location loc, BinaryFn fn, mlir::Value x, mlir::Value y) {
    switch (fn) {
    case BinaryFn::add:
        return mlir::arith::AddFOp::create(b, loc, x, y);
    case BinaryFn::sub:
        return mlir::arith::SubFOp::create(b, loc, x, y);
    case BinaryFn::mul:
        return mlir::arith::MulFOp::create(b, loc, x, y);
    case BinaryFn::div:
        return mlir::arith::DivFOp::create(b, loc, x, y);
    case BinaryFn::max:
        return mlir::arith::MaximumFOp::create(b, loc, x, y);
    case BinaryFn::min:
        return mlir::arith::MinimumFOp::create(b, loc, x, y);
    }
    llvm_unreachable("unhandled BinaryFn");
}

mlir::Value reduceIdentity(mlir::OpBuilder &b, mlir::Location loc, ReduceFn fn, mlir::Type type) {
    switch (fn) {
    case ReduceFn::sum:
        return negZero(b, loc, type);
    case ReduceFn::max:
        return infinity(b, loc, type, /*negative=*/true);
    case ReduceFn::min:
        return infinity(b, loc, type, /*negative=*/false);
    }
    llvm_unreachable("unhandled ReduceFn");
}

mlir::Value reduceCombine(mlir::OpBuilder &b, mlir::Location loc, ReduceFn fn, mlir::Value acc, mlir::Value x) {
    switch (fn) {
    case ReduceFn::sum:
        return mlir::arith::AddFOp::create(b, loc, acc, x);
    case ReduceFn::max:
        return mlir::arith::MaximumFOp::create(b, loc, acc, x);
    case ReduceFn::min:
        return mlir::arith::MinimumFOp::create(b, loc, acc, x);
    }
    llvm_unreachable("unhandled ReduceFn");
}

//===----------------------------------------------------------------------===//
// Index helpers
//===----------------------------------------------------------------------===//

/// Row-major linear index of `ivs` in a space of `extents`.
mlir::Value linearize(mlir::OpBuilder &b, mlir::Location loc, mlir::ValueRange ivs, mlir::ValueRange extents) {
    if (ivs.empty())
        return indexConst(b, loc, 0);
    mlir::Value linear = ivs[0];
    for (auto [iv, extent] : llvm::zip_equal(ivs.drop_front(), extents.drop_front()))
        linear = mlir::arith::AddIOp::create(b, loc, mlir::arith::MulIOp::create(b, loc, linear, extent), iv);
    return linear;
}

/// Inverse of linearize.
Indices delinearize(mlir::OpBuilder &b, mlir::Location loc, mlir::Value linear, mlir::ValueRange extents) {
    Indices ivs(extents.size());
    for (int64_t d = static_cast<int64_t>(extents.size()) - 1; d >= 0; --d) {
        ivs[d] = mlir::arith::RemUIOp::create(b, loc, linear, extents[d]);
        linear = mlir::arith::DivUIOp::create(b, loc, linear, extents[d]);
    }
    return ivs;
}

mlir::Value product(mlir::OpBuilder &b, mlir::Location loc, mlir::ValueRange values) {
    mlir::Value result = indexConst(b, loc, 1);
    for (mlir::Value v : values)
        result = mlir::arith::MulIOp::create(b, loc, result, v);
    return result;
}

//===----------------------------------------------------------------------===//
// Shared op bodies
//===----------------------------------------------------------------------===//

/// C + A·B over a leading batch (rank 3) or not (rank 2); B is [.., N, K] with `transposeB`.
/// Accumulates in f32 (or the widest type if wider) from C, sequentially over k; narrows once at the end.
mlir::Value buildMatmul(mlir::OpBuilder &b, mlir::Location loc, mlir::Value A, mlir::Value B, mlir::Value C,
                        bool transposeB) {
    auto cType = mlir::cast<mlir::RankedTensorType>(C.getType());
    mlir::Type aElem = mlir::getElementTypeOrSelf(A), cElem = cType.getElementType();
    mlir::Type accType = b.getF32Type();
    for (mlir::Type t : {aElem, cElem})
        if (t.getIntOrFloatBitWidth() > accType.getIntOrFloatBitWidth())
            accType = t;

    int64_t rank = cType.getRank();
    mlir::Value K = getExtents(b, loc, A)[rank - 1];
    Indices extents = getExtents(b, loc, C);
    mlir::Value dest = buildEmpty(b, loc, cType, extents);
    return buildTensor(b, loc, dest, extents, [&](mlir::OpBuilder &nb, mlir::Location nloc, mlir::ValueRange ivs) {
        mlir::ValueRange batch = ivs.drop_back(2);
        mlir::Value m = ivs[rank - 2], n = ivs[rank - 1];
        mlir::Value c = convertScalar(nb, nloc, mlir::tensor::ExtractOp::create(nb, nloc, C, ivs), accType);
        mlir::Value sum = buildFold(nb, nloc, K, c, [&](mlir::OpBuilder &fb, mlir::Location floc, mlir::Value k,
                                                        mlir::Value acc) {
            Indices aIdx(batch.begin(), batch.end()), bIdx(batch.begin(), batch.end());
            aIdx.append({m, k});
            bIdx.append(transposeB ? Indices{n, k} : Indices{k, n});
            mlir::Value a = convertScalar(fb, floc, mlir::tensor::ExtractOp::create(fb, floc, A, aIdx), accType);
            mlir::Value bv = convertScalar(fb, floc, mlir::tensor::ExtractOp::create(fb, floc, B, bIdx), accType);
            return mlir::arith::AddFOp::create(fb, floc, acc, mlir::arith::MulFOp::create(fb, floc, a, bv));
        });
        return convertScalar(nb, nloc, sum, cElem);
    });
}

/// Extents of a reshape result: static dims as given; dynamic dims from the adjacent-group reassociation
/// (collapse: product of the group; expand: the source dim divided by the group's static dims), or, with a
/// single dynamic result dim, the element count divided by the static dims.
llvm::FailureOr<Indices> getReshapeResultExtents(mlir::OpBuilder &b, mlir::Location loc, mlir::Value input,
                                                 mlir::RankedTensorType outType) {
    auto inType = mlir::cast<mlir::RankedTensorType>(input.getType());
    Indices inExtents = getExtents(b, loc, input);
    Indices outExtents;
    for (int64_t size : outType.getShape())
        outExtents.push_back(mlir::ShapedType::isDynamic(size) ? mlir::Value() : indexConst(b, loc, size));
    if (outType.hasStaticShape())
        return outExtents;

    auto divideOutStatic = [&](mlir::Value total, llvm::ArrayRef<int64_t> outDims) -> llvm::FailureOr<mlir::Value> {
        int64_t dynamicCount = llvm::count_if(outDims, [&](int64_t d) { return outType.isDynamicDim(d); });
        if (dynamicCount != 1)
            return mlir::failure();
        int64_t staticProduct = 1;
        for (int64_t d : outDims)
            if (!outType.isDynamicDim(d))
                staticProduct *= outType.getDimSize(d);
        return mlir::Value(mlir::arith::DivUIOp::create(b, loc, total, indexConst(b, loc, staticProduct)));
    };
    auto setDynamic = [&](llvm::ArrayRef<int64_t> outDims, mlir::Value v) {
        for (int64_t d : outDims)
            if (outType.isDynamicDim(d))
                outExtents[d] = v;
    };

    if (auto reassoc = mlir::getReassociationIndicesForReshape(inType, outType)) {
        bool collapse = inType.getRank() > outType.getRank();
        for (auto [g, group] : llvm::enumerate(*reassoc)) {
            if (collapse) {
                Indices groupExtents;
                for (int64_t d : group)
                    groupExtents.push_back(inExtents[d]);
                setDynamic({static_cast<int64_t>(g)}, product(b, loc, groupExtents));
                continue;
            }
            llvm::SmallVector<int64_t> outDims(group.begin(), group.end());
            if (llvm::none_of(outDims, [&](int64_t d) { return outType.isDynamicDim(d); }))
                continue;
            llvm::FailureOr<mlir::Value> extent = divideOutStatic(inExtents[g], outDims);
            if (mlir::failed(extent))
                return mlir::failure();
            setDynamic(outDims, *extent);
        }
        return outExtents;
    }

    llvm::SmallVector<int64_t> allDims = llvm::to_vector(llvm::seq<int64_t>(0, outType.getRank()));
    llvm::FailureOr<mlir::Value> extent = divideOutStatic(product(b, loc, inExtents), allDims);
    if (mlir::failed(extent))
        return mlir::failure();
    setDynamic(allDims, *extent);
    return outExtents;
}


/// Accumulation type for reductions over `elem`: floats narrower than f32 accumulate in f32 (as torch does
/// for bf16 / f16), everything else in its own type. The result is narrowed once at the end.
mlir::Type accumulationType(mlir::OpBuilder &b, mlir::Type elem) {
    if (mlir::isa<mlir::FloatType>(elem) && elem.getIntOrFloatBitWidth() < 32)
        return b.getF32Type();
    return elem;
}

} // namespace

//===----------------------------------------------------------------------===//
// Op hooks. `operands` are the converted operands, in ODS order.
//===----------------------------------------------------------------------===//

llvm::FailureOr<llvm::SmallVector<mlir::Value>> MatmulOp::lowerToReference(mlir::OpBuilder &b,
                                                                           mlir::ValueRange operands) {
    return llvm::SmallVector<mlir::Value>{
        buildMatmul(b, getLoc(), operands[0], operands[1], operands[2], getTransposeB().has_value())};
}

llvm::FailureOr<llvm::SmallVector<mlir::Value>> BatchMatmulOp::lowerToReference(mlir::OpBuilder &b,
                                                                                mlir::ValueRange operands) {
    return llvm::SmallVector<mlir::Value>{
        buildMatmul(b, getLoc(), operands[0], operands[1], operands[2], getTransposeB().has_value())};
}

llvm::FailureOr<llvm::SmallVector<mlir::Value>> EwUnaryOp::lowerToReference(mlir::OpBuilder &b,
                                                                            mlir::ValueRange operands) {
    UnaryFn fn = getFn();
    return llvm::SmallVector<mlir::Value>{buildElementwise(
        b, getLoc(), operands, mlir::getElementTypeOrSelf(getType()),
        [&](mlir::OpBuilder &nb, mlir::Location loc, mlir::ValueRange x) { return applyUnary(nb, loc, fn, x[0]); })};
}

llvm::FailureOr<llvm::SmallVector<mlir::Value>> EwBinaryOp::lowerToReference(mlir::OpBuilder &b,
                                                                             mlir::ValueRange operands) {
    if (!mlir::isa<mlir::FloatType>(mlir::getElementTypeOrSelf(getType()))) {
        emitOpError("reference lowering requires a floating-point element type");
        return mlir::failure();
    }
    BinaryFn fn = getFn();
    return llvm::SmallVector<mlir::Value>{
        buildElementwise(b, getLoc(), operands, mlir::getElementTypeOrSelf(getType()),
                         [&](mlir::OpBuilder &nb, mlir::Location loc, mlir::ValueRange x) {
                             return applyBinary(nb, loc, fn, x[0], x[1]);
                         })};
}

llvm::FailureOr<llvm::SmallVector<mlir::Value>> CastOp::lowerToReference(mlir::OpBuilder &b,
                                                                         mlir::ValueRange operands) {
    mlir::Type from = mlir::getElementTypeOrSelf(operands[0]), to = mlir::getElementTypeOrSelf(getType());
    if (!isConvertibleScalarType(from) || !isConvertibleScalarType(to)) {
        emitOpError("reference lowering supports float and signless integer element types only");
        return mlir::failure();
    }
    return llvm::SmallVector<mlir::Value>{buildElementwise(
        b, getLoc(), operands, to,
        [&](mlir::OpBuilder &nb, mlir::Location loc, mlir::ValueRange x) { return convertScalar(nb, loc, x[0], to); })};
}

llvm::FailureOr<llvm::SmallVector<mlir::Value>> ReduceOp::lowerToReference(mlir::OpBuilder &b,
                                                                           mlir::ValueRange operands) {
    mlir::Location loc = getLoc();
    mlir::Value input = operands[0];
    auto outType = mlir::cast<mlir::RankedTensorType>(getType());
    mlir::Type elem = outType.getElementType();
    mlir::Type accType = accumulationType(b, elem);
    ReduceFn fn = getFn();
    int64_t axis = getAxis();

    Indices outExtents = getExtents(b, loc, input);
    mlir::Value axisExtent = outExtents[axis];
    outExtents.erase(outExtents.begin() + axis);
    mlir::Value dest = buildEmpty(b, loc, outType, outExtents);
    return llvm::SmallVector<mlir::Value>{
        buildTensor(b, loc, dest, outExtents, [&](mlir::OpBuilder &nb, mlir::Location nloc, mlir::ValueRange ivs) {
            mlir::Value acc = buildFold(
                nb, nloc, axisExtent, reduceIdentity(nb, nloc, fn, accType),
                [&](mlir::OpBuilder &fb, mlir::Location floc, mlir::Value k, mlir::Value acc) {
                    Indices idx(ivs.begin(), ivs.end());
                    idx.insert(idx.begin() + axis, k);
                    mlir::Value x = mlir::tensor::ExtractOp::create(fb, floc, input, idx);
                    return reduceCombine(fb, floc, fn, acc, convertScalar(fb, floc, x, accType));
                });
            return convertScalar(nb, nloc, acc, elem);
        })};
}

// Row-wise softmax over the last axis, textbook form: m = max_j x, s = sum_j exp(x - m), y = exp(x - m) / s,
// computed in the accumulation type (f32 for bf16) and narrowed once per output element.
// A fully masked (-inf) row gives NaN, as in torch.softmax.
llvm::FailureOr<llvm::SmallVector<mlir::Value>> SoftmaxOp::lowerToReference(mlir::OpBuilder &b,
                                                                            mlir::ValueRange operands) {
    mlir::Location loc = getLoc();
    mlir::Value input = operands[0];
    auto type = mlir::cast<mlir::RankedTensorType>(getType());
    mlir::Type elem = type.getElementType();
    mlir::Type accType = accumulationType(b, elem);
    Indices extents = getExtents(b, loc, input);
    mlir::Value rows = extents[0], cols = extents[1];

    mlir::Value dest = buildEmpty(b, loc, type, extents);
    return llvm::SmallVector<mlir::Value>{buildLoopNest(
        b, loc, rows, dest, [&](mlir::OpBuilder &nb, mlir::Location nloc, mlir::ValueRange rowIv, mlir::Value t) {
            mlir::Value i = rowIv[0];
            auto load = [&](mlir::OpBuilder &lb, mlir::Location lloc, mlir::Value j) -> mlir::Value {
                return convertScalar(lb, lloc, mlir::tensor::ExtractOp::create(lb, lloc, input, mlir::ValueRange{i, j}),
                                     accType);
            };
            mlir::Value max = buildFold(nb, nloc, cols, infinity(nb, nloc, accType, /*negative=*/true),
                                        [&](mlir::OpBuilder &fb, mlir::Location floc, mlir::Value j, mlir::Value acc) {
                                            return mlir::arith::MaximumFOp::create(fb, floc, acc, load(fb, floc, j));
                                        });
            auto shiftedExp = [&](mlir::OpBuilder &eb, mlir::Location eloc, mlir::Value j) -> mlir::Value {
                return mlir::math::ExpOp::create(eb, eloc,
                                                 mlir::arith::SubFOp::create(eb, eloc, load(eb, eloc, j), max));
            };
            mlir::Value sum = buildFold(nb, nloc, cols, negZero(nb, nloc, accType),
                                        [&](mlir::OpBuilder &fb, mlir::Location floc, mlir::Value j, mlir::Value acc) {
                                            return mlir::arith::AddFOp::create(fb, floc, acc, shiftedExp(fb, floc, j));
                                        });
            return buildLoopNest(
                nb, nloc, cols, t, [&](mlir::OpBuilder &rb, mlir::Location rloc, mlir::ValueRange colIv, mlir::Value r) {
                    mlir::Value y = convertScalar(
                        rb, rloc, mlir::arith::DivFOp::create(rb, rloc, shiftedExp(rb, rloc, colIv[0]), sum), elem);
                    return mlir::tensor::InsertOp::create(rb, rloc, y, r, mlir::ValueRange{i, colIv[0]}).getResult();
                });
        })};
}

// Input dim i maps to result dim broadcast_dims[i]; a size-1 input dim mapped to a wider result dim is
// replicated (read at index 0). Result dims no input dim maps to are replicated. A rank-0 input is a scalar.
// A dynamic result dim takes its extent from a mapped input dim that is not size 1 (a dynamic input dim is
// taken as equal, not broadcast); otherwise nothing in the op says how wide it is, and the hook fails.
llvm::FailureOr<llvm::SmallVector<mlir::Value>> BroadcastOp::lowerToReference(mlir::OpBuilder &b,
                                                                              mlir::ValueRange operands) {
    mlir::Location loc = getLoc();
    mlir::Value input = operands[0];
    auto inType = mlir::cast<mlir::RankedTensorType>(input.getType());
    auto outType = mlir::cast<mlir::RankedTensorType>(getType());
    llvm::ArrayRef<int64_t> dims = getBroadcastDims();

    Indices inExtents = getExtents(b, loc, input);
    Indices outExtents(outType.getRank());
    for (int64_t d = 0; d < outType.getRank(); ++d)
        if (!outType.isDynamicDim(d))
            outExtents[d] = indexConst(b, loc, outType.getDimSize(d));
    for (auto [i, d] : llvm::enumerate(dims))
        if (outType.isDynamicDim(d) && inType.getDimSize(i) != 1)
            outExtents[d] = inExtents[i];
    if (llvm::is_contained(outExtents, mlir::Value())) {
        emitOpError("reference lowering cannot size a dynamic result dim that is replicated "
                    "(no input dim of the same size maps to it)");
        return mlir::failure();
    }

    mlir::Value dest = buildEmpty(b, loc, outType, outExtents);
    return llvm::SmallVector<mlir::Value>{
        buildTensor(b, loc, dest, outExtents, [&](mlir::OpBuilder &nb, mlir::Location nloc, mlir::ValueRange ivs) {
            Indices idx;
            for (auto [i, d] : llvm::enumerate(dims)) {
                bool replicated = inType.getDimSize(i) == 1 && outType.getDimSize(d) != 1;
                idx.push_back(replicated ? indexConst(nb, nloc, 0) : ivs[d]);
            }
            return mlir::tensor::ExtractOp::create(nb, nloc, input, idx).getResult();
        })};
}

// result[ivs] = input[ivs permuted back]: result dim i is input dim permutation[i].
llvm::FailureOr<llvm::SmallVector<mlir::Value>> TransposeOp::lowerToReference(mlir::OpBuilder &b,
                                                                              mlir::ValueRange operands) {
    mlir::Location loc = getLoc();
    mlir::Value input = operands[0];
    llvm::ArrayRef<int64_t> perm = getPermutation();
    Indices inExtents = getExtents(b, loc, input), outExtents;
    for (int64_t p : perm)
        outExtents.push_back(inExtents[p]);

    mlir::Value dest = buildEmpty(b, loc, mlir::cast<mlir::RankedTensorType>(getType()), outExtents);
    return llvm::SmallVector<mlir::Value>{
        buildTensor(b, loc, dest, outExtents, [&](mlir::OpBuilder &nb, mlir::Location nloc, mlir::ValueRange ivs) {
            Indices idx(perm.size());
            for (auto [i, p] : llvm::enumerate(perm))
                idx[p] = ivs[i];
            return mlir::tensor::ExtractOp::create(nb, nloc, input, idx).getResult();
        })};
}

// Row-major reshape: the result element at row-major position p is the input element at position p.
llvm::FailureOr<llvm::SmallVector<mlir::Value>> ReshapeOp::lowerToReference(mlir::OpBuilder &b,
                                                                            mlir::ValueRange operands) {
    mlir::Location loc = getLoc();
    mlir::Value input = operands[0];
    auto outType = mlir::cast<mlir::RankedTensorType>(getType());
    llvm::FailureOr<Indices> outExtents = getReshapeResultExtents(b, loc, input, outType);
    if (mlir::failed(outExtents)) {
        emitOpError("reference lowering cannot infer the dynamic result dims of this reshape");
        return mlir::failure();
    }
    Indices inExtents = getExtents(b, loc, input);

    mlir::Value dest = buildEmpty(b, loc, outType, *outExtents);
    return llvm::SmallVector<mlir::Value>{
        buildTensor(b, loc, dest, *outExtents, [&](mlir::OpBuilder &nb, mlir::Location nloc, mlir::ValueRange ivs) {
            mlir::Value linear = linearize(nb, nloc, ivs, *outExtents);
            return mlir::tensor::ExtractOp::create(nb, nloc, input, delinearize(nb, nloc, linear, inExtents))
                .getResult();
        })};
}

// extract<rows> %t, %i = row i of %t; extract<cols> %t, %j = column j of %t.
llvm::FailureOr<llvm::SmallVector<mlir::Value>> ExtractOp::lowerToReference(mlir::OpBuilder &b,
                                                                            mlir::ValueRange operands) {
    mlir::Location loc = getLoc();
    mlir::Value input = operands[0], idx = operands[1];
    bool rows = getAxis() == Axis::rows;
    mlir::Value extent = getExtents(b, loc, input)[rows ? 1 : 0];

    mlir::Value dest = buildEmpty(b, loc, mlir::cast<mlir::RankedTensorType>(getType()), extent);
    return llvm::SmallVector<mlir::Value>{
        buildTensor(b, loc, dest, extent, [&](mlir::OpBuilder &nb, mlir::Location nloc, mlir::ValueRange ivs) {
            Indices at = rows ? Indices{idx, ivs[0]} : Indices{ivs[0], idx};
            return mlir::tensor::ExtractOp::create(nb, nloc, input, at).getResult();
        })};
}

// update<rows> %v, %i outs(%d) = %d with row i replaced by %v; update<cols> replaces column i.
llvm::FailureOr<llvm::SmallVector<mlir::Value>> UpdateOp::lowerToReference(mlir::OpBuilder &b,
                                                                           mlir::ValueRange operands) {
    mlir::Location loc = getLoc();
    mlir::Value vec = operands[0], idx = operands[1], dest = operands[2];
    bool rows = getAxis() == Axis::rows;
    return llvm::SmallVector<mlir::Value>{buildLoopNest(
        b, loc, getExtents(b, loc, vec), dest,
        [&](mlir::OpBuilder &nb, mlir::Location nloc, mlir::ValueRange ivs, mlir::Value t) {
            mlir::Value x = mlir::tensor::ExtractOp::create(nb, nloc, vec, ivs);
            Indices at = rows ? Indices{idx, ivs[0]} : Indices{ivs[0], idx};
            return mlir::tensor::InsertOp::create(nb, nloc, x, t, at).getResult();
        })};
}

// Inlines the region; the inlined ops are lowered by their own hooks. seki.yield is consumed here.
llvm::FailureOr<llvm::SmallVector<mlir::Value>> FusedComputationOp::lowerToReference(mlir::OpBuilder &b,
                                                                                     mlir::ValueRange operands) {
    mlir::Block &body = getBody().front();
    mlir::IRMapping mapping;
    mapping.map(body.getArguments(), operands);
    for (mlir::Operation &op : body.without_terminator())
        b.clone(op, mapping);
    return llvm::SmallVector<mlir::Value>{
        mapping.lookupOrDefault(mlir::cast<YieldOp>(body.getTerminator()).getValue())};
}

} // namespace mlir::seki
