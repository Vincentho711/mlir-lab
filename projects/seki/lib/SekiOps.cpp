#include "seki/SekiOps.h"
#include "seki/SekiTargetInfo.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"

#define GET_OP_CLASSES // Emit method bodies like build(), print(), ...
#include "seki/SekiOps.cpp.inc"

namespace mlir::seki {

namespace {
// Shared helper functions
llvm::SmallVector<mlir::utils::IteratorType> getMatmulLoopIteratorTypes(int64_t batchRank) {
    llvm::SmallVector<mlir::utils::IteratorType> types;
    // Leading batch dims: each is parallel.
    for (int64_t i = 0; i < batchRank; ++i)
        types.push_back(mlir::utils::IteratorType::parallel);
    // For MxKxN, M is parallel, each M-tile's output is independent of every other M-tile.
    types.push_back(mlir::utils::IteratorType::parallel);
    // For MxKxN, K-tile accumulate into the same output tile.
    types.push_back(mlir::utils::IteratorType::reduction);
    return types;
}

llvm::SmallVector<mlir::OpFoldResult> getMatmulTileSizes(mlir::OpBuilder &b, SekiTargetInfo &info, int64_t batchRank) {
    llvm::SmallVector<mlir::OpFoldResult> tileSizes;
    for (int64_t i = 0; i < batchRank; ++i)
        tileSizes.push_back(b.getIndexAttr(1));
    tileSizes.push_back(b.getIndexAttr(info.getMACRows()));
    tileSizes.push_back(b.getIndexAttr(info.getMACCols()));
    return tileSizes;
}

llvm::SmallVector<mlir::Range> getMatmulIterationDomain(mlir::OpBuilder &b, mlir::Location loc, mlir::Value A, int64_t batchRank) {
    auto aType = mlir::cast<mlir::RankedTensorType>(A.getType());
    llvm::ArrayRef<int64_t> aShape = aType.getShape();
    // A's shape is [batch..., M, K], batchRank leading dims, then M then K.
    llvm::SmallVector<mlir::Range> domain;
    mlir::OpFoldResult zero = b.getIndexAttr(0);
    mlir::OpFoldResult one = b.getIndexAttr(1);
    for (int64_t i = 0; i < batchRank; ++i)
        domain.push_back({zero, b.getIndexAttr(aShape[i]), one}); // this batch dimension runs from 0 to its full size, stepping by 1.
    // M is the second-to-last dim of A; K is the last dim of A.
    domain.push_back({zero, b.getIndexAttr(aShape[batchRank]), one}); // M
    domain.push_back({zero, b.getIndexAttr(aShape[batchRank + 1]), one}); // K
    // E.g. seki.batch_matmul on A: tensor<4x256x512xbf16> (batchRank=1, aShape=[4,256,512])
    // aShape[0] = 4 -> Range(0, 4, 1)
    // aShape[1] = 256 -> Range(0, 256, 1)
    // aShape[2] = 512 -> Range(0, 512, 1)
    // Result: domain = [Range{0,4,1}, Range{0,256,1}, Range{0,512,1}], exactly [batch, M, K]
    return domain;
}

// Builds a (possibly rank-reducing) 2D slice of 'src' at the given full-rank offsets/sizes.
// tensor.extract_slice %src[off0, off1, ...] [sz0, sz1, ...] [str0, str1, ..]
//    : srcType to resultType
// For each dimension i independently:
//   - offset_i = the starting index into %src along dimension i.
//                This is the "which tile" we are on: offset_i = tileIndex * tileSize.
//   - size_i   = how many elements to take along dimension i, starting from offset_i. Ths is the tile size itself, constant across calls.
//   - stride_i = the sstep between taken elements (1 = every slice is contiguous sub-block, never strided).
// E.g. a 4x6 source matrix, 0-indexed:
//
//        col: 0   1   2   3   4   5
//   row 0   [ 00  01  02  03  04  05 ]
//   row 1   [ 10  11  12  13  14  15 ]
//   row 2   [ 20  21  22  23  24  25 ]
//   row 3   [ 30  31  32  33  34  35 ]
//
// tensor.extract_slice %src[2, 3] [2, 3] [1, 1] : tensor<4x6xf32> to tensor<2x3xf32>
//   offsets = [2, 3]  -> start at row 2, col 3
//   sizes   = [2, 3]  -> take 2 rows, 3 columns from there
//   result (2x3): [ 23  24  25
//                    33  34  35 ]
//
// Example (batchRank=0, no reduction needed -- seki.matmul):
//   src = A, a tensor<256x512xbf16>
//   offsets = [128, 256], sizes = [128, 128]  (M-tile, K-tile)
//   dim0=128, dim1=128
//   -> emits: tensor.extract_slice %A[128, 256] [128, 128] [1, 1]
//             : tensor<256x512xbf16> to tensor<128x128xbf16>
//      (source rank 2, result rank 2 -- ordinary slice, no reduction)
//
// Example (batchRank=1, rank reduction -- seki.batch_matmul):
//   src = A, a tensor<4x256x512xbf16> (batch_matmul, batch=4)
//   offsets = [2, 128, 256], sizes = [1, 128, 128]  (batch idx 2, same M/K tile)
//   dim0=128, dim1=128
//   -> emits: tensor.extract_slice %A[2, 128, 256] [1, 128, 128] [1, 1, 1]
//             : tensor<4x256x512xbf16> to tensor<128x128xbf16>
//      (source rank 3, result rank 2 -- the size-1 batch dim is dropped
//       entirely from the result type; this is only legal because its
//       size is statically 1)
mlir::Value sliceTo2D(mlir::OpBuilder &b, mlir::Location loc, mlir::Value src, llvm::ArrayRef<mlir::OpFoldResult> offsets,
                      llvm::ArrayRef<mlir::OpFoldResult> sizes) {
    auto srcType = mlir::cast<mlir::RankedTensorType>(src.getType());
    // Stride is always 1.
    llvm::SmallVector<mlir::OpFoldResult> strides(offsets.size(), b.getIndexAttr(1));
    // Result is always 2D, derived from `sizes` directly so a dynamic
    // (boundary-clamped) tile size is preserved correctly instead of being
    // read as a compile-time constant. When source has more than 2 dims
    // (batchRank > 0), this drops the leading (always-size-1) batch dims
    // via rank reduction.
    auto resultType = mlir::tensor::ExtractSliceOp::inferCanonicalRankReducedResultType(2, srcType, sizes);
    return mlir::tensor::ExtractSliceOp::create(b, loc, resultType, src, offsets, sizes, strides);
}

// Shared tiled-implementation logic for seki.matmul and sek.batch_matmul.
// offsets and sizes are exactly the iteration-domain tile: [batch..., M, K].
// E.g. batchRank = 0, transposeB=false:
//    A: tensor<256x512xbf16>, B: tensor<512x256xbf16>, C: tensor<256x256xf32>
//    offsets = [128, 256], sizes = [128, 128]
//
//    M-tile size = sizes[0] = 128, K-tile size = sizes[1] = 128 (sliceTo2D reads
//    these from `sizes` directly; either may be dynamic on a boundary tile).
//
//    A slice : offset/sizes used as is
//      tensor.extract_slice %A[128,256][128,128][1,1] : tensor<256x512xbf16> to tensor<128x128xbf16>
//
//    B slice (tranposeB = false, B is [K,N]):
//      nSize = B's shape[1] = 256, N is never tile, taken in full
//      bOffsets = [offsets[1], 0] = [256,0], K-tile offset, N from 0.
//      bSizes = [sizes[1], nSize] = [128,256]
//      -> tensor.extract_slice %B[256,0][128x256][1,1]
//        : tensor<512x256xbf16> to tensor<128x256xbf16>
//
//    C slice (output tile --M-tile, full N):
//      cOffsets = [offsets[0], 0] = [128, 0]
//      cSizes   = [sizes[0], nSize] = [128, 256]
//      -> tensor<256x256xf32> to tensor<128x256xf32>
//
//    New op: seki.matmul ins(%aSlice, %bSlice : tensor<128x128xbf16>,
//            tensor<128x256xbf16>) outs(%cSlice : tensor<128x256xf32>) -> tensor<128x256xf32>
// E.g. batchRank=0, transposeB=true:
//    Suppose B is actually tensor<256x512xbf16> (N=256, K=512, i.e. [N, K]) layout,
//    this is the shape %K_T's original producer bad before tranpose is folded away.
//      nSize = B's shape[0] = 256 (N is dim 0 now, not dim 1)
//      bOffsets = [0, offset[1]] = [0, 256]  (N from 0, K-tile offset)
//      bSizes   = [nSize, sizes[1]] = [256, 128]
//      -> tensor.extract_slice %B[0, 256][256, 128][1, 1] : tensor<256x512xbf16> to tensor<256x128xbf16>
//    New op carries {transpose_b}, telling the smaller matmul to interpret this [256,128] (i.e. [N, K]) slice
//    the same way the original interpreted the whole [256,512] tensor.
mlir::FailureOr<mlir::TilingResult> getMatmulTiledImplementation(mlir::OpBuilder &b, mlir::Location loc, mlir::Value A, mlir::Value B,
                                                                 mlir::Value C, bool transposeB, llvm::ArrayRef<mlir::OpFoldResult> offsets,
                                                                 mlir::ArrayRef<mlir::OpFoldResult> sizes, int64_t batchRank) {
    mlir::OpFoldResult zero = b.getIndexAttr(0);

    // A slice: offsets/sizes already [batch, M, K]. M/K tile sizes are read
    // directly off `sizes` by sliceTo2D itself, not here as compile-time
    // constants, since either may be a dynamic, boundary-clamped value.
    mlir::Value aSlice = sliceTo2D(b, loc, A, offsets, sizes);

    // B slice: physical layout depends on transposeB.
    auto bType = mlir::cast<mlir::RankedTensorType>(B.getType());
    llvm::SmallVector<mlir::OpFoldResult> bOffsets(offsets.begin(), offsets.begin() + batchRank);
    llvm::SmallVector<mlir::OpFoldResult> bSizes(sizes.begin(), sizes.begin() + batchRank);
    int64_t nSize;
    if (!transposeB) {
        // B is [batch..., K, N]: k-tile at offsets[batchRank+1], N taken in full.
        nSize = bType.getShape()[batchRank + 1];
        bOffsets.push_back(offsets[batchRank + 1]);
        bOffsets.push_back(zero);
        bSizes.push_back(sizes[batchRank + 1]);
        bSizes.push_back(b.getIndexAttr(nSize));
    } else {
        // B is [batch..., N, K]: N is taken in full, K-tile at offset[batchRank + 1].
        nSize = bType.getShape()[batchRank];
        bOffsets.push_back(zero);
        bOffsets.push_back(offsets[batchRank + 1]);
        bSizes.push_back(b.getIndexAttr(nSize));
        bSizes.push_back(sizes[batchRank + 1]);
    }

    mlir::Value bSlice = sliceTo2D(b, loc, B, bOffsets, bSizes);

    // C slice: [batch..., M, N], M-tile at offsets[batchRank], N in full.
    llvm::SmallVector<mlir::OpFoldResult> cOffsets(offsets.begin(), offsets.begin() + batchRank);
    llvm::SmallVector<mlir::OpFoldResult> cSizes(sizes.begin(), sizes.begin() + batchRank);
    cOffsets.push_back(offsets[batchRank]);
    cOffsets.push_back(zero);
    cSizes.push_back(sizes[batchRank]);
    cSizes.push_back(b.getIndexAttr(nSize));
    mlir::Value cSlice = sliceTo2D(b, loc, C, cOffsets, cSizes);

    // Build the new, smaller 2D seki.matmul on the three slices.
    mlir::UnitAttr transposeBAttr = transposeB ? b.getUnitAttr() : nullptr;
    auto tiledMatmul = MatmulOp::create(b, loc, cSlice.getType(), aSlice, bSlice,
                                        cSlice, transposeBAttr);

    return mlir::TilingResult{
        {tiledMatmul}, {tiledMatmul.getResult()}, {aSlice.getDefiningOp(), bSlice.getDefiningOp(), cSlice.getDefiningOp()}};
}

// Computes the output tile's offsets/sizes for a DPS matmul: the same region as the C-slice
// inside getMatmulTiledImplementation (M-tile, full N), but derived from C's own shape directly,
// since getResultTilePosition is never given B, only C.
//
// E.g.
//  C: tensor<256x256xf32>, offsets=[128,256], sizes=[128,128]
//  nSize = C's shape[1] = 256 (C's own N, read directly off C)
//  resultOffsets = [offsets[0], 0] = [128, 0]
//  resultSizes   = [size[0], 256] = [128, 256]
//
// This tells tileUsingSCF: " the 128x256 tile this iteration just computed
// belongs at [128,0] in the full 256x256 output", i.e. rows 128..255, all 256
// columns. tileUsingSCF uses this to emit:
//  tensor.insert_slice %tiledResult into %fullOutput[128, 0] [128, 256] [1, 1].
// stitching each M-tile's result back into the right rows of the final 256x256 tensor
// after all K-tile iterations for the M-tile have accumulated into it.
void getMatmulResultSliceParams(mlir::OpBuilder &b, mlir::Value C,
                                llvm::ArrayRef<mlir::OpFoldResult> offsets,
                                llvm::ArrayRef<mlir::OpFoldResult> sizes,
                                int64_t batchRank,
                                llvm::SmallVectorImpl<mlir::OpFoldResult> &resultOffsets,
                                llvm::SmallVectorImpl<mlir::OpFoldResult> &resultSizes) {
    auto cType = mlir::cast<mlir::RankedTensorType>(C.getType());
    // C's shape is [batch..., M, N], N is the dim right after M.
    int64_t nSize = cType.getShape()[batchRank + 1];
    mlir::OpFoldResult zero = b.getIndexAttr(0);

    resultOffsets.assign(offsets.begin(), offsets.begin() + batchRank);
    resultSizes.assign(sizes.begin(), sizes.begin() + batchRank);
    resultOffsets.push_back(offsets[batchRank]); // M offset
    resultOffsets.push_back(zero);               // N from 0
    resultSizes.push_back(sizes[batchRank]);     // M size
    resultSizes.push_back(b.getIndexAttr(nSize));// N in full
}

// Everything both getTileSizes and getTiledImplementation need to know about a single-group reshape.
struct ReshapeGroupInfo {
    llvm::SmallVector<mlir::ReassociationIndices> reassoc; // indexed by the smaller-rank side
    bool isMerge;                     // true: input is bigger-rank (a merge), false: output is bigger (a split).
    int64_t smallerDim;               // the one non-trivial dim, on the smaller-rank side
    int64_t outerDim, innerDim;       // the two corresponding dims on the bigger-rank side, in order
    int64_t outerSize, innerSize;     // their static sizes, read off the bigger-rank side.
};

// Validates that `inputType`/`outputType` form exactly the shape of reshape we support: a single adjacent pair of dimensions
// on one side collapsing into (or expanding from) one dimension on the other side, with every other dimension passing through unchanged.
// E.g. merge: tensor<4x256x512xf32> -> tensor<(4*256)x512xf32>
//      input bigger (rank 3 vs 2); reassoc indexed by output: [[0,1], [2]]
//      -> group {0,1} is the non-trivial one: outerDim=0 (size 4), innerDim=1 (size 256)
// E.g. split: tensor<(4*256)x512xf32> -> tensor<4x256x512xf32>
//      output bigger (rank 2 vs 3); reassoc indexed by input: [[0,1], [2]]
//      -> group {0,1} is the non-trivial one: outerDim=0 (size 4), innerDim=1 (size 256)
mlir::FailureOr<ReshapeGroupInfo> getReshapeSingleGroupInfo(mlir::Operation *op, mlir::RankedTensorType inputType,
                                                             mlir::RankedTensorType outputType) {
    if (inputType.getRank() == outputType.getRank())
        return op->emitOpError("reshape tiling requires input and output ranks to differ (a pure merge or split)");

    auto reassocOpt = mlir::getReassociationIndicesForReshape(inputType, outputType);
    if (!reassocOpt)
        return op->emitOpError("input/output shapes are not expressible as a row-major reshape with adjacent-dimension groups");

    bool isMerge = inputType.getRank() > outputType.getRank();
    mlir::RankedTensorType biggerType = isMerge ? inputType : outputType;

    int64_t nonTrivialDim = -1, count = 0;
    for (auto [dim, group] : llvm::enumerate(*reassocOpt)) {
        if (group.size() == 1) continue;
        if (group.size() != 2)
            return op->emitOpError("only merging/splitting exactly two adjacent dimensions is supported, found a group of ") << group.size();
        ++count;
        nonTrivialDim = static_cast<int64_t>(dim);
    }
    if (count != 1)
        return op->emitOpError("only a single merge/split group is supported, found ") << count << " non-trivial groups";

    ReshapeGroupInfo info;
    info.reassoc = llvm::SmallVector<mlir::ReassociationIndices>(*reassocOpt);
    info.isMerge = isMerge;
    info.smallerDim = nonTrivialDim;
    info.outerDim = info.reassoc[nonTrivialDim][0];
    info.innerDim = info.reassoc[nonTrivialDim][1];
    info.outerSize = biggerType.getDimSize(info.outerDim);
    info.innerSize = biggerType.getDimSize(info.innerDim);
    return info;
}
} // namespace

mlir::LogicalResult MatmulOp::getResultTilePosition(mlir::OpBuilder &b, unsigned resultNumber,
                                                    llvm::ArrayRef<mlir::OpFoldResult> offsets,
                                                    llvm::ArrayRef<mlir::OpFoldResult> sizes,
                                                    llvm::SmallVector<mlir::OpFoldResult> &resultOffsets,
                                                    llvm::SmallVector<mlir::OpFoldResult> &resultSizes) {
    getMatmulResultSliceParams(b, getC(), offsets, sizes, /*batchRank=*/0, resultOffsets, resultSizes);
    return mlir::success();
}

// Forwards to the shared helper with batchRank=0: seki.matmul has no leading batch dimension, so offsets/sizes
// are exactly [M, K] (2 entries), and A/B/C are read directly via the op's own accessors.
mlir::FailureOr<mlir::TilingResult> MatmulOp::getTiledImplementation(mlir::OpBuilder &b, llvm::ArrayRef<OpFoldResult> offsets,
                                                                     llvm::ArrayRef<mlir::OpFoldResult> sizes) {
    return getMatmulTiledImplementation(b, getLoc(), getA(), getB(), getC(), getTransposeB().has_value(), offsets, sizes, /*batchRank=*/0);
}

// batchRank=1: offsets/sizes are [batch, M, K]. Forwards to the same shared helper MatmulOp uses.
mlir::FailureOr<mlir::TilingResult> BatchMatmulOp::getTiledImplementation(mlir::OpBuilder &b, llvm::ArrayRef<mlir::OpFoldResult> offsets,
                                                                          llvm::ArrayRef<mlir::OpFoldResult> sizes) {
    return getMatmulTiledImplementation(b, getLoc(), getA(), getB(), getC(), getTransposeB().has_value(), offsets, sizes, /*batchRank=*/1);
}

// batchRank = 1: output tile's position now also needs a offset/size entry.
mlir::LogicalResult BatchMatmulOp::getResultTilePosition(mlir::OpBuilder &b, unsigned resultNumber,
                                                         llvm::ArrayRef<mlir::OpFoldResult> offsets, llvm::ArrayRef<mlir::OpFoldResult> sizes,
                                                         llvm::SmallVector<mlir::OpFoldResult> &resultOffsets, llvm::SmallVector<mlir::OpFoldResult> &resultSizes) {
    getMatmulResultSliceParams(b, getC(), offsets, sizes, /*batchRank=*/1, resultOffsets, resultSizes);
    return mlir::success();
}

llvm::SmallVector<mlir::utils::IteratorType> MatmulOp::getLoopIteratorTypes() {
    return getMatmulLoopIteratorTypes(/*batchRank=*/0);
}

llvm::SmallVector<mlir::Range> MatmulOp::getIterationDomain(mlir::OpBuilder &b) {
    return getMatmulIterationDomain(b, getLoc(), getA(), /*batchRank=*/0);
}

llvm::SmallVector<mlir::utils::IteratorType> BatchMatmulOp::getLoopIteratorTypes() {
    return getMatmulLoopIteratorTypes(/*batchRank=*/1);
}

llvm::SmallVector<mlir::Range> BatchMatmulOp::getIterationDomain(mlir::OpBuilder &b) {
    return getMatmulIterationDomain(b, getLoc(), getA(), /*batchRank=*/1);
}

llvm::FailureOr<llvm::SmallVector<mlir::OpFoldResult>> MatmulOp::getTileSizes(mlir::OpBuilder &b, SekiTargetInfo &info) {
    return getMatmulTileSizes(b, info, /*batchRank=*/0);
}

llvm::FailureOr<llvm::SmallVector<mlir::OpFoldResult>> BatchMatmulOp::getTileSizes(mlir::OpBuilder &b, SekiTargetInfo &info) {
    return getMatmulTileSizes(b, info, /*batchRank=*/1);
}

llvm::SmallVector<mlir::utils::IteratorType> SoftmaxOp::getLoopIteratorTypes() {
    // Only S_q: each row's softmax is independent of every other row.
    return {mlir::utils::IteratorType::parallel};
}

llvm::SmallVector<mlir::Range> SoftmaxOp::getIterationDomain(mlir::OpBuilder &b) {
    auto inputType = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    mlir::OpFoldResult zero = b.getIndexAttr(0);
    mlir::OpFoldResult one = b.getIndexAttr(1);
    // S_q is dim 0; the iteration domain has exactly this one entry.
    return {mlir::Range{zero, b.getIndexAttr(inputType.getShape()[0]), one}};
}

mlir::FailureOr<mlir::TilingResult> SoftmaxOp::getTiledImplementation(mlir::OpBuilder &b, llvm::ArrayRef<mlir::OpFoldResult> offsets,
                                                                      llvm::ArrayRef<mlir::OpFoldResult> sizes) {
    auto inputType = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    int64_t sK = inputType.getShape()[1];

    llvm::SmallVector<mlir::OpFoldResult> sliceOffsets = {offsets[0], b.getIndexAttr(0)};
    llvm::SmallVector<mlir::OpFoldResult> sliceSizes = {sizes[0], b.getIndexAttr(sK)};

    llvm::SmallVector<mlir::OpFoldResult> sliceStrides(2, b.getIndexAttr(1));
    auto sliceType = mlir::cast<mlir::RankedTensorType>(mlir::tensor::ExtractSliceOp::inferResultType(inputType, sliceSizes));
    mlir::Value inputSlice = mlir::tensor::ExtractSliceOp::create(b, getLoc(), sliceType, getInput(), sliceOffsets, sliceSizes, sliceStrides);

    auto tiledSoftmax = SoftmaxOp::create(b, getLoc(), inputSlice.getType(), inputSlice);

    return mlir::TilingResult{{tiledSoftmax}, {tiledSoftmax.getResult()}, {inputSlice.getDefiningOp()}};
}

mlir::LogicalResult SoftmaxOp::getResultTilePosition(mlir::OpBuilder &b, unsigned resultNumber, llvm::ArrayRef<mlir::OpFoldResult> offsets, llvm::ArrayRef<mlir::OpFoldResult> sizes,
                                                     llvm::SmallVector<mlir::OpFoldResult> &resultOffsets, llvm::SmallVector<mlir::OpFoldResult> &resultSizes) {
    auto inputType = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    resultOffsets = {offsets[0], b.getIndexAttr(0)};
    resultSizes = {sizes[0], b.getIndexAttr(inputType.getShape()[1])};
    return mlir::success();
}

mlir::LogicalResult SoftmaxOp::verify() {
    auto inputType = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    if (inputType.getRank() != 2)
        return emitOpError("expected rank-2 input (S_q x S_k), got rank ") << inputType.getRank();
    return mlir::success();
}

llvm::SmallVector<mlir::seki_hw::HardwareUnit> SoftmaxOp::getRequiredUnits() {
    return {mlir::seki_hw::HardwareUnit::VecEngine};
}

llvm::FailureOr<llvm::SmallVector<mlir::OpFoldResult>> SoftmaxOp::getTileSizes(mlir::OpBuilder &b, SekiTargetInfo &info) {
    auto inputType = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    int64_t sK = inputType.getShape()[1];
    if (sK > info.getMACCols()) {
        emitOpError("reduction axis S_k = ") << sK << " exceeds the hardware's single-tile width ("
            << info.getMACCols() << "); multi-tile online softmax (seki.flash_attention) is not yet implemented";
        return mlir::failure();
    }
    return llvm::SmallVector<mlir::OpFoldResult>{b.getIndexAttr(info.getMACRows())};
}

// Tells the framework that C (operand index 2) is the destination for C_out = A * B + C_in
mlir::MutableOperandRange MatmulOp::getDpsInitsMutable() {
    return MutableOperandRange(getOperation(), /*start=*/2, /*length=*/1);
}

mlir::LogicalResult MatmulOp::verify() {
    auto A = mlir::cast<mlir::RankedTensorType>(getA().getType());
    auto B = mlir::cast<mlir::RankedTensorType>(getB().getType());
    auto C = mlir::cast<mlir::RankedTensorType>(getC().getType());

    // Check 2-D dimension of all inputs
    if (A.getRank() != 2)
        return emitOpError("A must be 2-D, got rank ") << A.getRank();
    if (B.getRank() != 2)
        return emitOpError("B must be 2-D, got rank ") << B.getRank();
    if (C.getRank() != 2)
        return emitOpError("C must be 2-D, got rank ") << C.getRank();

    // A: [M, K]
    // B: [K, N] normally, or [N, K] with tranpose_b
    // C: [M, N]
    // Check A, B and C shape compatability for matmul
    bool transB = getTransposeB().has_value();
    int64_t M = A.getDimSize(0), K = A.getDimSize(1);
    int64_t Krow = transB ? B.getDimSize(1) : B.getDimSize(0);
    int64_t N = transB ? B.getDimSize(0) : B.getDimSize(1);
    if (K != Krow)
        return emitOpError("inner dimensions must match: A K (")
            << K << ") != B K (" << Krow << ")";
    if (M != C.getDimSize(0))
        return emitOpError("M dimensions mismatch: A rows (")
            << M << ") != C rows (" << B.getDimSize(0) << ")";
    if (N != C.getDimSize(1))
        return emitOpError("N dimensions mismatch: B columns (")
            << N << ") != C columns (" << C.getDimSize(1) << ")";

    // Type checks
    if (!mlir::isa<mlir::FloatType>(A.getElementType()))
        return emitOpError("A must have floating-point element type, got ")
            << A.getElementType();
    if (A.getElementType() != B.getElementType())
        return emitOpError("A and B element types must match: ")
            << A.getElementType() << " vs " << B.getElementType();
    // C (accumulator) may differ from A/B — mixed-precision MACs (e.g. bf16 inputs,
    // f32 accumulator) are legal; the hardware output mode is driven by C's element type.
    if (!mlir::isa<mlir::FloatType>(C.getElementType()))
        return emitOpError("C must have floating-point element type, got ")
            << C.getElementType();

    return mlir::success();
}

// Tells the framework that C (operand index 2) is the destination for C_out = A * B + C_in
mlir::MutableOperandRange BatchMatmulOp::getDpsInitsMutable() {
    return MutableOperandRange(getOperation(), /*start=*/2, /*length=*/1);
}

llvm::SmallVector<mlir::utils::IteratorType> EwUnaryOp::getLoopIteratorTypes() {
    // Every dimension is independent and parallel -- no reduction dimension
    // exists for a pure elementwise op (unlike seki.matmul's K, or even
    // seki.softmax's implicit S_k).
    auto inputType = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    return llvm::SmallVector<mlir::utils::IteratorType>(
        inputType.getRank(), mlir::utils::IteratorType::parallel);
}

llvm::SmallVector<mlir::Range> EwUnaryOp::getIterationDomain(mlir::OpBuilder &b) {
    auto inputType = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    mlir::OpFoldResult zero = b.getIndexAttr(0);
    mlir::OpFoldResult one = b.getIndexAttr(1);
    llvm::SmallVector<mlir::Range> domain;
    for (int64_t dimSize : inputType.getShape())
        domain.push_back(mlir::Range{zero, b.getIndexAttr(dimSize), one});
    return domain;
}

mlir::FailureOr<mlir::TilingResult> EwUnaryOp::getTiledImplementation(mlir::OpBuilder &b, llvm::ArrayRef<mlir::OpFoldResult> offsets,
                                                                      llvm::ArrayRef<mlir::OpFoldResult> sizes) {
    auto inputType = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    llvm::SmallVector<mlir::OpFoldResult> strides(inputType.getRank(), b.getIndexAttr(1));
    auto sliceType = mlir::cast<mlir::RankedTensorType>(
        mlir::tensor::ExtractSliceOp::inferResultType(inputType, sizes));
    mlir::Value inputSlice = mlir::tensor::ExtractSliceOp::create(
        b, getLoc(), sliceType, getInput(), offsets, sizes, strides);

    auto tiledOp = EwUnaryOp::create(b, getLoc(), inputSlice.getType(), getFnAttr(), inputSlice);

    return mlir::TilingResult{{tiledOp}, {tiledOp.getResult()}, {inputSlice.getDefiningOp()}};
}

mlir::LogicalResult EwUnaryOp::getResultTilePosition(mlir::OpBuilder &b, unsigned resultNumber, llvm::ArrayRef<mlir::OpFoldResult> offsets, llvm::ArrayRef<mlir::OpFoldResult> sizes,
                                                     llvm::SmallVector<mlir::OpFoldResult> &resultOffsets, llvm::SmallVector<mlir::OpFoldResult> &resultSizes) {
    // SameOperandsAndResultType: the output tile sits at exactly the same
    // position as the input tile -- no iteration-domain-to-tensor-coordinate
    // remapping needed, unlike seki.matmul.
    resultOffsets = llvm::SmallVector<mlir::OpFoldResult>(offsets);
    resultSizes = llvm::SmallVector<mlir::OpFoldResult>(sizes);
    return mlir::success();
}

llvm::FailureOr<llvm::SmallVector<mlir::OpFoldResult>> EwUnaryOp::getTileSizes(mlir::OpBuilder &b, SekiTargetInfo &info) {
    auto inputType = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    // No M/K/N asymmetry for a pure elementwise op -- every dimension gets
    // the same hardware tile size.
    return llvm::SmallVector<mlir::OpFoldResult>(inputType.getRank(), b.getIndexAttr(info.getMACRows()));
}

mlir::LogicalResult EwUnaryOp::verify() {
    auto inputType = mlir::cast<mlir::TensorType>(getInput().getType());
    if (!mlir::isa<mlir::FloatType>(inputType.getElementType()))
        return emitOpError("requires floating-point element type, got ")
               << inputType.getElementType();
    return mlir::success();
}

mlir::LogicalResult ReduceOp::verify() {
    auto in = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    auto out = mlir::cast<mlir::RankedTensorType>(getOutput().getType());
    int64_t rank = in.getRank();
    int64_t axis = getAxis();

    if (axis < 0 || axis >= rank)
        return emitOpError("axis ") << axis << " out of range for rank-" << rank << " input";
    if (out.getRank() != rank - 1)
        return emitOpError("output rank must be input rank minus 1 (")
               << (rank - 1) << "), got " << out.getRank();
    for (int64_t i = 0, j = 0; i < rank; ++i) {
        if (i == axis) continue; // i walks the input dimensions, j walks the output dimensions - and j only advances when i is not the axis being reduced.
        // j lags i by 1 after the axis, i=j before the axis
        // Check that the dimension of input[i] and output[j] is the same
        if (in.getDimSize(i) != out.getDimSize(j))
            return emitOpError("output dim ") << j << " (" << out.getDimSize(j)
                << ") must match input dim " << i << " (" << in.getDimSize(i) << ")";
        ++j;
    }
    return mlir::success();
}

mlir::LogicalResult BatchMatmulOp::verify() {
    auto A = mlir::cast<mlir::RankedTensorType>(getA().getType());
    auto B = mlir::cast<mlir::RankedTensorType>(getB().getType());
    auto C = mlir::cast<mlir::RankedTensorType>(getC().getType());

    if (A.getRank() != 3) return emitOpError("A must be 3-D, got rank ") << A.getRank();
    if (B.getRank() != 3) return emitOpError("B must be 3-D, got rank ") << B.getRank();
    if (C.getRank() != 3) return emitOpError("C must be 3-D, got rank ") << C.getRank();

    // Check if B is transposed, get the right dim
    bool transB = getTransposeB().has_value();
    int64_t batchA = A.getDimSize(0), M = A.getDimSize(1), K = A.getDimSize(2);
    int64_t batchB = B.getDimSize(0);
    int64_t Krow   = transB ? B.getDimSize(2) : B.getDimSize(1);
    int64_t N      = transB ? B.getDimSize(1) : B.getDimSize(2);

    if (batchA != batchB) return emitOpError("batch mismatch: A=") << batchA << " B=" << batchB;
    if (K != Krow)        return emitOpError("inner dimension mismatch: A K=") << K << " B K=" << Krow;
    if (batchA != C.getDimSize(0)) return emitOpError("C batch must equal A batch");
    if (M != C.getDimSize(1))      return emitOpError("C rows must equal A rows");
    if (N != C.getDimSize(2))      return emitOpError("C cols must equal B cols");

    if (!mlir::isa<mlir::FloatType>(A.getElementType()))
        return emitOpError("requires floating-point element type");
    if (A.getElementType() != B.getElementType())
        return emitOpError("A and B element types must match");
    // C may differ from A/B — mixed-precision accumulators are legal.
    if (!mlir::isa<mlir::FloatType>(C.getElementType()))
        return emitOpError("C must have floating-point element type");
    return mlir::success();
}

llvm::SmallVector<mlir::utils::IteratorType> BroadcastOp::getLoopIteratorTypes() {
    // Iteration domain is anchored  on the output's rank, broadcast produces a tensor with
    // more dimensions that it consumes. Every output dimension is independent and parallel, no reduction,
    // just replication.
    auto outputType = mlir::cast<mlir::RankedTensorType>(getOutput().getType());
    return llvm::SmallVector<mlir::utils::IteratorType>(
        outputType.getRank(), mlir::utils::IteratorType::parallel
    );
}

llvm::SmallVector<mlir::Range> BroadcastOp::getIterationDomain(mlir::OpBuilder &b) {
    // One entry {offset, size, stride} per output dimension, each spanning the output's own full extent.
    // E.g. output : tensor<4x8x512x512xf32> -> domain [Range{0,4,1},Range{0,8,1},Range{0,512,1},Range{0,512,1}]
    auto outputType = mlir::cast<mlir::RankedTensorType>(getOutput().getType());
    mlir::OpFoldResult zero = b.getIndexAttr(0);
    mlir::OpFoldResult one = b.getIndexAttr(1);
    llvm::SmallVector<mlir::Range> domain;
    for (int64_t dimSize : outputType.getShape())
        domain.push_back(mlir::Range{zero, b.getIndexAttr(dimSize), one});
    return domain;
}

mlir::FailureOr<mlir::TilingResult> BroadcastOp::getTiledImplementation(mlir::OpBuilder &b, llvm::ArrayRef<mlir::OpFoldResult> offsets,
                                                                        llvm::ArrayRef<mlir::OpFoldResult> sizes) {
    auto inputType = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    auto outputType = mlir::cast<mlir::RankedTensorType>(getOutput().getType());
    llvm::ArrayRef<int64_t> dims = getBroadcastDims(); // dims[i] = which output dim input dim i maps to
    // E.g. input: tensor<512x512xf32>, output : tensor<4x8x512x512xf32>, broadcast_dims = [2, 3].
    // Input dim 0 (size 512) maps to output dim 2 (also size 512)
    // Loop through each input dimension
    llvm::SmallVector<mlir::OpFoldResult> inputOffsets, inputSizes;
    for (int64_t i = 0; i < inputType.getRank(); ++i) {
        // Comparing input and output dims sizes to work out whether an input dim is being broadcast.
        // 1. Sizes match (input.shape[i] == output.shape[d])
        // When we are building a tile, for say offsets=[0,0,256,384],sizes=[4,8,128,128] (output space), dim 2's tile is offset=256, size=128,
        // since input dim 0 is output dim 2 with no actual duplication, the input needs exactly that [256:384] slice, copy straight through.
        // 2. Sizes dont' match (input.shape[i] == 1, output.shape[d] > 1), this dim is being broadcast.
        // The single input is replicated across every position of that output dim, no matter which output tile we are building. Always read index 0, size 1.
        int64_t outDim = dims[i];
        if (inputType.getDimSize(i) == outputType.getDimSize(outDim)) {
            // Not broadcast, just relocate, pass the output tile's own offset/size straight through.
            inputOffsets.push_back(offsets[outDim]);
            inputSizes.push_back(sizes[outDim]);
        } else {
            // Genuine broadcast, input dim size 1, output dim size > 1.
            // E.g. %x : tensor<1xf32> holding a single value (say 3.0), broadcast up to tensor<300xf32>.
            // Semantically, this produces 300 copies of the one value : [3.0, 3.0, ...]. inputShape[0] = 1, output.shape[0] = 300.
            // When tiling 30 at tile-size 128, produces 3 output tiles: offsets[0]/size[128], offsets=[128]/sizes=[128], offsets=[256]/sizes=[44].
            // Tile 1, needs the value at... where, in a tensor that only has one element?
            // Tile 2, needs the value at position 128? There is no position 128. %x only has index 0.
            // Tile 3, same problem.
            // This is no sliding window bcause the input doesn't have elements to slide across, it has exactly 1. Every single output tile, no matter which 128
            // chunk it covers, needs the same input value: index 0, size 1.
            inputOffsets.push_back(b.getIndexAttr(0));
            inputSizes.push_back(b.getIndexAttr(1));
        }
    }

    llvm::SmallVector<mlir::OpFoldResult> inputStrides(inputType.getRank(), b.getIndexAttr(1));
    auto inputSliceType = mlir::cast<mlir::RankedTensorType>(
        mlir::tensor::ExtractSliceOp::inferResultType(inputType, inputSizes));
    mlir::Value inputSlice = mlir::tensor::ExtractSliceOp::create(
        b, getLoc(), inputSliceType, getInput(), inputOffsets, inputSizes, inputStrides);
    // inputSlice = tensor.extract_slice %mask[256, 384] [128, 128] [1, 1] : tensor<512x512xf32> to tensor<128x128xf32>

    // Build the tiled broadcast's own result type directly from the output-side `sizes` we were given, there's no existing output-shaped value to slice
    // from (broadcast has no destination operand), so the shape has to be constructed explicitly, dimension by dimension.
    llvm::SmallVector<int64_t> outputTileShape;
    for (mlir::OpFoldResult size : sizes)
        outputTileShape.push_back(
            mlir::getConstantIntValue(size).value_or(mlir::ShapedType::kDynamic));
    auto outputTileType = mlir::RankedTensorType::get(outputTileShape, outputType.getElementType());
    // outputTileType = tensor<4x8x128x128xf32>

    // broadcast_dims itself is unchanged: it's an index-based mapping (which dimension maps to which), not a size-based one, so the same attribute is
    // valid for the smaller tiled op too.
    auto tiledOp = BroadcastOp::create(b, getLoc(), outputTileType, inputSlice, getBroadcastDimsAttr());

    return mlir::TilingResult{{tiledOp}, {tiledOp.getResult()}, {inputSlice.getDefiningOp()}};
}

mlir::LogicalResult BroadcastOp::getResultTilePosition(mlir::OpBuilder &b, unsigned resultNumber, llvm::ArrayRef<mlir::OpFoldResult> offsets, llvm::ArrayRef<mlir::OpFoldResult> sizes,
                                                       llvm::SmallVector<mlir::OpFoldResult> &resultOffsets, llvm::SmallVector<mlir::OpFoldResult> &resultSizes) {
    // Broadcast's iteration domain is alreaydy the output's own shape
    resultOffsets = llvm::SmallVector<mlir::OpFoldResult>(offsets);
    resultSizes = llvm::SmallVector<mlir::OpFoldResult>(sizes);
    return mlir::success();
}

llvm::FailureOr<llvm::SmallVector<mlir::OpFoldResult>> BroadcastOp::getTileSizes(mlir::OpBuilder &b, SekiTargetInfo &info) {
    auto outputType = mlir::cast<mlir::RankedTensorType>(getOutput().getType());
    return llvm::SmallVector<mlir::OpFoldResult>(outputType.getRank(), b.getIndexAttr(info.getMACRows()));
}

mlir::LogicalResult BroadcastOp::verify() {
    auto in  = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    auto out = mlir::cast<mlir::RankedTensorType>(getOutput().getType());
    auto dims = getBroadcastDims();

    if (static_cast<int64_t>(dims.size()) != in.getRank())
        return emitOpError("broadcast_dims size (") << dims.size()
               << ") must equal input rank (" << in.getRank() << ")";
    if (out.getRank() < in.getRank())
        return emitOpError("output rank must be >= input rank");
    for (auto [i, d] : llvm::enumerate(dims)) {
        if (d < 0 || d >= out.getRank())
            return emitOpError("broadcast_dims[") << i << "]=" << d
                   << " out of range for output rank " << out.getRank();
        // Every mapped dim must either match the output size exactly, relocated, not broadcast, or be a genuine
        // size-1 broadcast source (replicated across the output dimension). Anything else, input size 5 maps to
        // output size 10, isn't a valid broadcast.
        int64_t inSize = in.getDimSize(i), outSize = out.getDimSize(d);
        if (inSize != outSize && inSize != 1)
            return emitOpError("broadcast_dims[") << i << "]=" << d
                   << ": input dim " << i << " has size " << inSize
                   << ", which must either equal output dim " << d
                   << "'s size (" << outSize << ") or be 1";
    }
    return mlir::success();
}

llvm::SmallVector<mlir::utils::IteratorType> TransposeOp::getLoopIteratorTypes() {
    // Anchored on output's rank. Each dimension is independent and parallel, transpose
    // just moves data around, never accumulates/reduces.
    auto outputType = mlir::cast<mlir::RankedTensorType>(getOutput().getType());
    return llvm::SmallVector<mlir::utils::IteratorType>(outputType.getRank(), mlir::utils::IteratorType::parallel);
}

llvm::SmallVector<mlir::Range> TransposeOp::getIterationDomain(mlir::OpBuilder &b) {
    // One entry per output dim, each spanning its own full extent.
    // E.g. output: tensor<512x256x384xf32> -> domain = [Range{0,512,1}, Range{0,256,1}, Range{0,384,1}]
    auto outputType = mlir::cast<mlir::RankedTensorType>(getOutput().getType());
    mlir::OpFoldResult zero = b.getIndexAttr(0);
    mlir::OpFoldResult one = b.getIndexAttr(1);
    llvm::SmallVector<mlir::Range> domain;
    for (int64_t dimSize : outputType.getShape())
        domain.push_back(mlir::Range{zero, b.getIndexAttr(dimSize), one});
    return domain;
}

// getTiledImplementation receives are expressed in output-space ordering (since getIterationDomain is achored on the output's shape).
// For transpose, the intput and output dimension orderings are different permutation of each other, so before we call ExtractSliceOp::create on %input, we have to translate
// the offsets/sizes we were given into the order %input's own dimensions actually use.
mlir::FailureOr<mlir::TilingResult> TransposeOp::getTiledImplementation(mlir::OpBuilder &b, llvm::ArrayRef<mlir::OpFoldResult> offsets,
                                                                        llvm::ArrayRef<mlir::OpFoldResult> sizes) {
    auto inputType = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    auto outputType = mlir::cast<mlir::RankedTensorType>(getOutput().getType());
    llvm::ArrayRef<int64_t> perm = getPermutation(); // perm[i] = which input dim output dim i comes from.

    // Build the input's own offsets/sizes by un-permutating the output side offsets/sizes we were given:
    // output dim i's tile becomes input dim perm[i]'s tile
    // E.g. input : tensor<256x384x512xf32>, output: tensor<512x256x384xf32>, permutation [2, 0, 1].
    // Output dim[0] = input dim[2], output dim[1] = input dim[0], output dim[2] = input dim[1].
    // If the call's output space offsets/sizes are [0,128,256] / [128,128,128], then:
    //     i=0: perm[0]=2, so output dim[0] maps to input dim[2], hence inputOffsets[2] = offsets[0] = 0, inputSizes[2] = sizes[0] = 128.
    //     i=1: perm[1]=0, so output dim[1] maps to input dim[0], hence inputOffsets[0] = offsets[1] = 128, inputSizes[0] = sizes[1] = 128.
    //     i=2: perm[2]=1, so output dim[2] maps to input dim[1], hence inputOffsets[1] = offsets[2] = 256, inputSizes[1] = sizes[2] = 128.
    llvm::SmallVector<mlir::OpFoldResult> inputOffsets(inputType.getRank());
    llvm::SmallVector<mlir::OpFoldResult> inputSizes(inputType.getRank());
    for (int64_t i = 0; i < outputType.getRank(); ++i) {
        inputOffsets[perm[i]] = offsets[i];
        inputSizes[perm[i]] = sizes[i];
    }

    llvm::SmallVector<mlir::OpFoldResult> inputStrides(inputType.getRank(), b.getIndexAttr(1));
    auto inputSliceType = mlir::cast<mlir::RankedTensorType>(
        mlir::tensor::ExtractSliceOp::inferResultType(inputType, inputSizes));
    mlir::Value inputSlice = mlir::tensor::ExtractSliceOp::create(
        b, getLoc(), inputSliceType, getInput(), inputOffsets, inputSizes, inputStrides);
    // inputSlice = tensor.extract_slice %input[128, 256, 0] [128, 128, 128] [1, 1, 1]
    //              : tensor<256x384x512xf32> to tensor<128x128x128xf32>

    // Build the tiled transpose's own result type directly from the output-side `sizes` we were given.
    llvm::SmallVector<int64_t> outputTileShape;
    for (mlir::OpFoldResult size : sizes) // output size <512x256x384
        outputTileShape.push_back(mlir::getConstantIntValue(size).value_or(mlir::ShapedType::kDynamic));
    auto outputTileType = mlir::RankedTensorType::get(outputTileShape, outputType.getElementType());

    // Permutation itself isunchanged, it is an index based map, so create the transpose op with the same permutation attribute
    // for the smaller tiled op.
    auto tiledOp = TransposeOp::create(b, getLoc(), outputTileType, inputSlice, getPermutationAttr());

    // struct TilingResult {SmallVector<Operation *> tileOps; SmallVector<Value> tiledValues; SmallVector<Operation *> generatedSlice;}
    // tiledOps, the new op(s) created (tiled TransposeOp instance)
    // tiledValues, which of those ops' results standin for this iteration's slice of the overall answer. The framework takes this value amd using getResultTilePosition's offset,
    // wraps it in a tensor.insert_slice back into the full output tensor.
    // generatedSlices, the slice (extract_slice ops) we created along the way.
    return mlir::TilingResult{{tiledOp}, {tiledOp.getResult()}, {inputSlice.getDefiningOp()}};
}

mlir::LogicalResult TransposeOp::getResultTilePosition(mlir::OpBuilder &b, unsigned resultNumber, llvm::ArrayRef<mlir::OpFoldResult> offsets, llvm::ArrayRef<mlir::OpFoldResult> sizes,
                                                       llvm::SmallVector<mlir::OpFoldResult> &resultOffsets, llvm::SmallVector<mlir::OpFoldResult> &resultSizes) {
    // The iteration domain is already the output's own shape, so the output-side offsets/sizes need no remapping here.
    resultOffsets = llvm::SmallVector<mlir::OpFoldResult>(offsets);
    resultSizes = llvm::SmallVector<mlir::OpFoldResult>(sizes);
    return mlir::success();
}

llvm::FailureOr<llvm::SmallVector<mlir::OpFoldResult>> TransposeOp::getTileSizes(mlir::OpBuilder &b, SekiTargetInfo &info) {
    // One entry per output dimension (== input rank too, here), uniform 128.
    auto outputType = mlir::cast<mlir::RankedTensorType>(getOutput().getType());
    return llvm::SmallVector<mlir::OpFoldResult>(outputType.getRank(), b.getIndexAttr(info.getMACRows()));
}

mlir::LogicalResult TransposeOp::verify() {
    auto in   = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    auto out  = mlir::cast<mlir::RankedTensorType>(getOutput().getType());
    // E.g. tensor<A x B x C> transpose to tensor<C x A x B> with permutation = [2, 0, 1]
    auto perm = getPermutation();
    int64_t rank = in.getRank();

    if (static_cast<int64_t>(perm.size()) != rank)
        return emitOpError("permutation size must equal input rank");
    if (out.getRank() != rank)
        return emitOpError("output rank must equal input rank");

    llvm::SmallVector<bool> seen(rank, false);
    // E.g. perm = [2, 0, 1]
    // i = [0, 1, 2], p = [2, 0 ,1]
    for (auto [i, p] : llvm::enumerate(perm)) {
        // Check if p is valid
        if (p < 0 || p >= rank)
            return emitOpError("permutation[") << i << "]=" << p << " out of range";
        // Check if there are duplicates in p
        if (seen[p])
            return emitOpError("duplicate value ") << p << " in permutation";
        seen[p] = true;
    }
    // Check if permutation agrees with output dimensions
    for (int64_t i = 0; i < rank; ++i)
        if (in.getDimSize(perm[i]) != out.getDimSize(i))
            return emitOpError("output dim ") << i << " must be input dim " << perm[i];
    return mlir::success();
}

// Every dim is parallel, no accumulaiton or reduction, only reshape.
llvm::SmallVector<mlir::utils::IteratorType> ReshapeOp::getLoopIteratorTypes() {
    auto outputType = mlir::cast<mlir::RankedTensorType>(getOutput().getType());
    return llvm::SmallVector<mlir::utils::IteratorType>(
        outputType.getRank(), mlir::utils::IteratorType::parallel);
}

llvm::SmallVector<mlir::Range> ReshapeOp::getIterationDomain(mlir::OpBuilder &b) {
    // One entry {offset, size, stride} per output dimension, each spanning the output's own full extent.
    // E.g. tensor<4x256x512xf32> -> tensor<(4*256)x512xf32>, domain [Range{0,1024,1},Range{0,512,1}]
    auto outputType = mlir::cast<mlir::RankedTensorType>(getOutput().getType());
    mlir::OpFoldResult zero = b.getIndexAttr(0);
    mlir::OpFoldResult one = b.getIndexAttr(1);
    llvm::SmallVector<mlir::Range> domain;
    for (int64_t dimSize : outputType.getShape())
        domain.push_back(mlir::Range{zero, b.getIndexAttr(dimSize), one});
    return domain;
}

// For each dimension of the iteration domain, how big a "step" to chop it into.
llvm::FailureOr<llvm::SmallVector<mlir::OpFoldResult>> ReshapeOp::getTileSizes(mlir::OpBuilder &b, SekiTargetInfo &info) {
    auto inputType = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    auto outputType = mlir::cast<mlir::RankedTensorType>(getOutput().getType());
    auto groupOrErr = getReshapeSingleGroupInfo(getOperation(), inputType, outputType);
    if (mlir::failed(groupOrErr))
        return mlir::failure();
    ReshapeGroupInfo &group = *groupOrErr;

    int64_t tile = info.getMACRows();
    // The inner (faster-varying) member must be tile-compatible: either it is a multiple of the tile size or the tile size
    // is a multiple of it.
    if (group.innerSize % tile != 0 && tile % group.innerSize != 0)
        return emitOpError("merge/split group's inner dimension (size ") << group.innerSize
            << ") is not compatible with the hardware tile size (" << tile << "): one must evenly divide the other";
    // Merge: the one non-trivial group lives entirely as a single flat output dimension (e.g. the (4*256) in tensor<(4*256)x512xf32>),
    //        there is only one thing to tile, it just gets the same uniform 128 as every other dimension.
    // Split: The one non-trivial group spans 2 separate, independently-tiled output dim (outerDim and innerDim, e.g. the 4 and 256 in
    //        tensor<4,256,512xf32>, split from the (4*256) input dim). The generic tiling framework builds one loop per output dim, independently.

    llvm::SmallVector<mlir::OpFoldResult> tileSizes(outputType.getRank(), b.getIndexAttr(tile));

    if (!group.isMerge) {
        // Split: outerDim/innerDim are independent output dimensions, each normally tiled at a uniform `tile`. Override that here so one of
        // the two is never partially tiled -- the other is then free to tile normally (even genuinely multi-tile) without ever producing a
        // non-contiguous combined region.
        //
        // E.g. tensor<300,1024xf32> -> tensor<300,4,256xf32> (innerSize=256 >= tile=128, a multiple of it):
        //   tileSizes[outerDim=1] = 1    -- always exactly one index (0,1,2, or 3)
        //   tileSizes[innerDim=2] = 128  -- tiles normally: [0:128), [128:256)
        //   Every call sees "one outer index x a (maybe partial) slice of inner" --
        //   always a clean contiguous chunk of the original flat 1024 dim
        //   (e.g. outer=2, inner=[0:128) -> flat [512,640)).
        //
        // E.g. tensor<300,16384xf32> -> tensor<300,256,64xf32> (innerSize=64 < tile=128, dividing it evenly):
        //   tileSizes[outerDim=1] = 128  -- tiles normally: [0:128), [128:256)
        //   tileSizes[innerDim=2] = 64   -- always its own full extent, never partial
        //   Every call sees "a (maybe partial) range of outer x the COMPLETE inner
        //   range" -- e.g. outer=[0:128) x full inner=[0:64) concatenates into one
        //   contiguous flat [0,8192) chunk. If inner were instead also partially
        //   tiled (say [0:32)), the same 128 outer indices would instead produce
        //   128 separate 32-wide fragments with gaps -- not one extract_slice.
        if (group.innerSize >= tile) {
            tileSizes[group.outerDim] = b.getIndexAttr(1);                 // outer: always exactly one index
            tileSizes[group.innerDim] = b.getIndexAttr(tile);              // inner: tiled normally
        } else {
            tileSizes[group.outerDim] = b.getIndexAttr(tile);              // outer: tiled normally
            tileSizes[group.innerDim] = b.getIndexAttr(group.innerSize);   // inner: always its full extent
        }
    }
    // Merge: the one non-trivial dim lives on the output side as a single
    // flat dimension -- it just gets the same uniform `tile` as everything
    // else; getTiledImplementation does the regime-dependent decomposition
    // when reading it back from the input side.
    // E.g. tensor<4, 256, 512xf32> -> tensor<1024, 512xf32>. The output has rank 2: dim0=1024, and dim1=512.
    // In getTileSizes, the default inialiser already gves tileSizes = [128, 128], and for merge, that's the final answer, no override needed. 
    return tileSizes;
}

mlir::FailureOr<mlir::TilingResult> ReshapeOp::getTiledImplementation(mlir::OpBuilder &b, llvm::ArrayRef<mlir::OpFoldResult> offsets,
                                                                      llvm::ArrayRef<mlir::OpFoldResult> sizes) {
    auto inputType = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    auto outputType = mlir::cast<mlir::RankedTensorType>(getOutput().getType());
    auto groupOrErr = getReshapeSingleGroupInfo(getOperation(), inputType, outputType);
    if (mlir::failed(groupOrErr))
        return mlir::failure();
    ReshapeGroupInfo &group = *groupOrErr;

    // Can't take SekiTargetInfo directly, reconstruct it from module
    auto mod = getOperation()->getParentOfType<mlir::ModuleOp>();
    SekiTargetInfo info(mod);
    int64_t tile = info.getMACRows();
    int64_t B = group.innerSize;
    mlir::AffineExpr d0 = mlir::getAffineDimExpr(0, b.getContext());
    mlir::AffineExpr d1 = mlir::getAffineDimExpr(1, b.getContext());

    llvm::SmallVector<mlir::OpFoldResult> inputOffsets(inputType.getRank());
    llvm::SmallVector<mlir::OpFoldResult> inputSizes(inputType.getRank());

    if (group.isMerge) {
        // E.g. tensor<4,256,512xf32> -> tensor<1024,512xf32>, merging input dims [0,1] (sizes 4, 256)
        // into output dim 0; output dim 1 (size 512) is a trivial passthrough from input dim 2.
        // reassoc = [[0,1], [2]] (indexed by output, the smaller rank side).
        // group.smallerDim=0, group.outerDim=0 (input, size 4).
        // group.innerDim=1 (input, size 256) -> B=256.

        // reassoc is indexed by output. Every traivial (size-1) group passes straight through to its one
        // corresponding input dim.
        for (auto [dim, g] : llvm::enumerate(group.reassoc)) {
            if (static_cast<int64_t>(dim) == group.smallerDim) continue; // the merge group, handled below.
            // E.g. dim=1, g=[2]: inputOffsets[2]=offsets[1], inputSizes[2]=sizes[1]
            // Output dim 1's tile copies through to input dim 2 unchanged.
            inputOffsets[g[0]] = offsets[dim];
            inputSizes[g[0]] = sizes[dim];
        }

        // offsets[smallerDim]/sizes[smallerDim] is the tile of the one flat merged output dim, decompose t
        // into the 2 input dims it came from.
        // E.g. the framework asks for the third tile of the merged dim: offsets[0]=256, sizes[0]=128 (rows 256:384 of the merged 1024).
        mlir::OpFoldResult flatOffset = offsets[group.smallerDim];
        mlir::OpFoldResult flatSize = sizes[group.smallerDim];

        if (B >= tile) {
            // Regime 1 (B=256 >= tile=128): a tile [o,o+128) always lies entirely inside one 256-wide outer-index block.
            // E.g. flatOffset=256: outerOffset = 256 floorDiv 256 = 1 (this is outer-index 1's block), outerSize = 1 (always,
            //      by construction), innerOffset = 256 mod 256 = 0 (start of that block), innerSize = flatSize = 128 (carries straight
            //      through). Result: inputOffsets=[1,0,0], inputSizes=[1,128,512]. -> tensor.extract_slice %input[1,0,0] [1,128,512] [1,1,1]
            //         : tensor<4x256x512xf32> to tensor<1x128x512xf32>
            //      ("outer-index 1's block, rows 0-127 of its 256, all 512 columns" -- exactly the data that flattens into output rows 256:384).
            inputOffsets[group.outerDim] = mlir::affine::makeComposedFoldedAffineApply(b, getLoc(), d0.floorDiv(B), {flatOffset});
            inputSizes[group.outerDim]   = b.getIndexAttr(1);
            inputOffsets[group.innerDim] = mlir::affine::makeComposedFoldedAffineApply(b, getLoc(), d0 % B, {flatOffset});
            inputSizes[group.innerDim]   = flatSize;
        } else {
            // Regime 2 (B < tile): e.g. outer=256, B=32 (tile=128), a tile
            // [o,o+128) always spans exactly 128/32=4 complete outer indices,
            // each contributing all 32 of its own elements (full inner range).
            inputOffsets[group.outerDim] = mlir::affine::makeComposedFoldedAffineApply(b, getLoc(), d0.floorDiv(B), {flatOffset});
            inputSizes[group.outerDim]   = mlir::affine::makeComposedFoldedAffineApply(b, getLoc(), d0.floorDiv(B), {flatSize});
            inputOffsets[group.innerDim] = b.getIndexAttr(0);
            inputSizes[group.innerDim]   = b.getIndexAttr(B);
        }
    } else {
        // Split is the exact mirror of the merge example, same number in reversed: tensor<1024,512xf32> -> tensor<4,256,512xf32>.
        // reassoc = [[0,1], [2]] now indexed by the input. outerDim=0, innerDim=1 are both output dims this time:B=256 still.
        // getTileSizes' Regime-1 override means the framework calls us with offsets=[2,128,0], sizes=[1,128,512] (outer fixed to a
        // index 2, inner tile [128:256), dim 2 full).

        // reassoc is indexed by input. Every trivial (size-1) group's one ouput dim passes straight through to its corresponding input dim.
        for (auto [dim, g] : llvm::enumerate(group.reassoc)) {
            if (static_cast<int64_t>(dim) == group.smallerDim) continue; // the split group, handled below
            // E.g. dim=1, g=[2]: inputOffsets[1]=offsets[2], inputSizes[1]=sizes[2] --
            // same passthrough as the merge example, mirrored.
            inputOffsets[dim] = offsets[g[0]];
            inputSizes[dim] = sizes[g[0]];
        }

        // outerDim/innerDim are 2 independently-tiled output dims. Combine them back into one flat input offset/size.
        // E.g. offsets[outerDim] = 2, offsets[innerDim] = 128: flatOffset = 2*256 + 128 = 640, the inverse of the merge example's
        //      floorDiv/mod producing outer=1, inner=0 from 256.
        mlir::OpFoldResult flatOffset = mlir::affine::makeComposedFoldedAffineApply(
            b, getLoc(), d0 * B + d1, {offsets[group.outerDim], offsets[group.innerDim]});
        mlir::OpFoldResult flatSize;
        if (B >= tile) {
            // outer is always exactly one index (tile size 1), the combined size is exactly the inner tile's own size.
            // E.g. flatSize = sizes[innerDim] = 128.
            flatSize = sizes[group.innerDim];
        } else {
            // inner is always its own full extent B, the combined size is however many complete outer indices this tile spans, times B.
            flatSize = mlir::affine::makeComposedFoldedAffineApply(b, getLoc(), d0 * B, {sizes[group.outerDim]});
        }
        // Result: inputOffsets=[640,0], inputSizes=[128,512].-> tensor.extract_slice %input[640,0] [128,512] [1,1]
        //    : tensor<1024x512xf32> to tensor<128x512xf32>
        inputOffsets[group.smallerDim] = flatOffset;
        inputSizes[group.smallerDim] = flatSize;
    }

    llvm::SmallVector<mlir::OpFoldResult> inputStrides(inputType.getRank(), b.getIndexAttr(1));
    auto inputSliceType = mlir::cast<mlir::RankedTensorType>(
        mlir::tensor::ExtractSliceOp::inferResultType(inputType, inputSizes));
    mlir::Value inputSlice = mlir::tensor::ExtractSliceOp::create(
        b, getLoc(), inputSliceType, getInput(), inputOffsets, inputSizes, inputStrides);

    llvm::SmallVector<int64_t> outputTileShape;
    for (mlir::OpFoldResult size : sizes)
        outputTileShape.push_back(mlir::getConstantIntValue(size).value_or(mlir::ShapedType::kDynamic));
    auto outputTileType = mlir::RankedTensorType::get(outputTileShape, outputType.getElementType());

    // A smaller seki.reshape on the slice, e.g. tensor<1x128x512xf32> -> tensor<128x512xf32> (merge) or tensor<128x512xf32> -> tensor<1x128x512xf32>
    // (split). Both are trivially valid: merging/splitting a leading size-1 dimension never needs any real decomposition.
    auto tiledOp = ReshapeOp::create(b, getLoc(), outputTileType, inputSlice);

    return mlir::TilingResult{{tiledOp}, {tiledOp.getResult()}, {inputSlice.getDefiningOp()}};
}

mlir::LogicalResult ReshapeOp::getResultTilePosition(mlir::OpBuilder &b, unsigned resultNumber, llvm::ArrayRef<mlir::OpFoldResult> offsets, llvm::ArrayRef<mlir::OpFoldResult> sizes,
                                                     llvm::SmallVector<mlir::OpFoldResult> &resultOffsets, llvm::SmallVector<mlir::OpFoldResult> &resultSizes) {
    resultOffsets = llvm::SmallVector<mlir::OpFoldResult>(offsets);
    resultSizes = llvm::SmallVector<mlir::OpFoldResult>(sizes);
    return mlir::success();
}

mlir::LogicalResult ReshapeOp::verify() {
    // ReshapeOp changes the shape of a tensor without changing the data or element type.
    // The total number of elements must stay the same, only the layout of dimensions changes. 
    auto in = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    auto out = mlir::cast<mlir::RankedTensorType>(getOutput().getType());
    bool staticIn = true, staticOut = true;
    int64_t inElems = 1, outElems = 1;

    if (in.getElementType() != out.getElementType())
        return emitOpError("element type mismatch");
    // Lopp through the dim of in, multiply all of the dim vars together
    // Lopp through the dim of out, multiply all of the dim vars together
    for (int64_t d : in.getShape()) { if (d < 0) staticIn = false; else inElems *= d; }
    for (int64_t d : out.getShape()) { if (d < 0) staticOut = false; else outElems *= d; }
    if (staticIn && staticOut && inElems != outElems)
        return emitOpError("element count mismatch: input=") << inElems << " output=" << outElems;
    return mlir::success();

}

mlir::LogicalResult ExtractOp::verify() {
    auto input = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    auto result = mlir::cast<mlir::RankedTensorType>(getResult().getType());
    if (input.getRank() != 2)
        return emitOpError("input must be a 2-D tensor, got rank ") << input.getRank();
    if (result.getRank() != 1)
        return emitOpError("result must be a 1-D tensor, got rank ") << result.getRank();
    if (input.getElementType() != result.getElementType())
        return emitOpError("input and result element types must match");

    bool isRows = (getAxis() == Axis::rows);
    int64_t expectedSize = isRows ? input.getDimSize(1) : input.getDimSize(0);
    int64_t actualSize = result.getDimSize(0);
    bool expectedSizeIsDynamic = mlir::ShapedType::isDynamic(expectedSize);
    bool actualSizeIsDynamic = mlir::ShapedType::isDynamic(actualSize);
    if (!expectedSizeIsDynamic && !actualSizeIsDynamic
        && expectedSize != actualSize)
        return emitOpError("result size (") << actualSize << ") must match input " << (isRows ? "column": "row")
                           << " count (" << expectedSize << ")";

    return mlir::success();
}

mlir::LogicalResult UpdateOp::verify() {
    auto vec = mlir::cast<mlir::RankedTensorType>(getVec().getType());
    auto dest = mlir::cast<mlir::RankedTensorType>(getDest().getType());

    if (dest.getRank() != 2)
        return emitOpError("dest must be a 2-D tensor, got rank ") << dest.getRank();
    if (vec.getRank() != 1)
        return emitOpError("vec must be a 1-D tensor, got rank ") << vec.getRank();
    if (vec.getElementType() != dest.getElementType())
        return emitOpError("vec and dest element types must match");

    bool isRows = (getAxis() == Axis::rows);
    int64_t expectedSize = isRows ? dest.getDimSize(1) : dest.getDimSize(0);
    int64_t actualSize = vec.getDimSize(0);
    bool expectedSizeIsDynamic = mlir::ShapedType::isDynamic(expectedSize);
    bool actualSizeIsDynamic = mlir::ShapedType::isDynamic(actualSize);
    if (!expectedSizeIsDynamic && !actualSizeIsDynamic
        && expectedSize != actualSize)
        return emitOpError("vec size (") << actualSize << ") must match dest " << (isRows ? "column" : "row")
               << " count (" << expectedSize << ")";
    return mlir::success();
}

llvm::SmallVector<mlir::seki_hw::HardwareUnit> MatmulOp::getRequiredUnits() {
    return {mlir::seki_hw::HardwareUnit::MACArray};
}

llvm::SmallVector<mlir::seki_hw::HardwareUnit> BatchMatmulOp::getRequiredUnits() {
    return {mlir::seki_hw::HardwareUnit::MACArray};
}

llvm::SmallVector<mlir::seki_hw::HardwareUnit> EwUnaryOp::getRequiredUnits() {
    return {mlir::seki_hw::HardwareUnit::VecEngine};
}

llvm::SmallVector<mlir::utils::IteratorType> EwBinaryOp::getLoopIteratorTypes() {
    // Every dimension is independent and parallel, no reduction dimension exists for pure elementwise op.
    auto lhsType = mlir::cast<mlir::RankedTensorType>(getLhs().getType());
    return llvm::SmallVector<mlir::utils::IteratorType>(
        lhsType.getRank(), mlir::utils::IteratorType::parallel
    );
}

// If this op's computation were expressed as a lop nest, what are the bounds of each loop?
// It returns a SmallVector<Range>, one {offset, size, stride} triple per logical loop the op needs.
// The results will be used by scf::tileUsingSCF, it takes each Range's size (e.g. 256, then 512) and divide
// it by the corresponding entry from getTileSize() (128, 128) to get the trip count for that loop level,
// 256/128 = 2 iterations outer, 512/128 = 4 iterations inner.
llvm::SmallVector<mlir::Range> EwBinaryOp::getIterationDomain(mlir::OpBuilder &b) {
    // One entry per rank
    // E.g. lhs : tensor<256x512xf32>
    auto lhsType = mlir::cast<mlir::RankedTensorType>(getLhs().getType());
    auto lhsShape = lhsType.getShape(); // lhs = ArrayRef<int64_t>{256, 512}
    mlir::OpFoldResult zero = b.getIndexAttr(0);
    mlir::OpFoldResult one = b.getIndexAttr(1);
    // Iterate through each dimension of the LHS shape to create {offset, size, stride} for each dimension.
    llvm::SmallVector<mlir::Range> domain;
    for (int64_t dimSize : lhsShape)
        domain.push_back(mlir::Range{zero, b.getIndexAttr(dimSize), one});
    return domain;
}

// Slice the operands down to just this tile, build a smaller instance of the op itself on those slices, and hand
// back the result.
mlir::FailureOr<mlir::TilingResult> EwBinaryOp::getTiledImplementation(mlir::OpBuilder &b, llvm::ArrayRef<mlir::OpFoldResult> offsets,
                                                                       llvm::ArrayRef<mlir::OpFoldResult> sizes) {
    auto lhsType = mlir::cast<mlir::RankedTensorType>(getLhs().getType()); // tensor<256x512xf32>
    llvm::SmallVector<mlir::OpFoldResult> strides(lhsType.getRank(), b.getIndexAttr(1)); // strides = [1, 1]
    auto sliceType = mlir::cast<mlir::RankedTensorType>(
        mlir::tensor::ExtractSliceOp::inferResultType(lhsType, sizes)
    ); // tensor<128x128xf32>

    mlir::Value lhsSlice = mlir::tensor::ExtractSliceOp::create(
        b, getLoc(), sliceType, getLhs(), offsets, sizes, strides
    ); // lhsSlice = tensor.extract_slice %lhs[128, 256] [128, 128] [1, 1] : tensor<256x512xf32> to tensor<128x128xf32>
    mlir::Value rhsSlice = mlir::tensor::ExtractSliceOp::create(
        b, getLoc(), sliceType, getRhs(), offsets, sizes, strides
    ); // same slice, same offsets/sizes, on %rhs
    auto tiledOp = EwBinaryOp::create(b, getLoc(), lhsSlice.getType(), getFnAttr(), lhsSlice, rhsSlice); // tiledOp = seki.ew_binary<fn> %lhsSlice, %rhsSlice : tensor<128x128xf32>

    // struct TilingResult {SmallVector<Operation *> tileOps; SmallVector<Value> tiledValues; SmallVector<Operation *> generatedSlice;}
    // tiledOps, the new op(s) created (EwBinarOp instance)
    // tiledValues, which of those ops' results standin for this iteration's slice of the overall answer. The framework takes this value amd using getResultTilePosition's offset,
    // wraps it in a tensor.insert_slice back into the full output tensor.
    // generatedSlices, the slice (extrac_slice ops) we created along the way.
    // E.g. the two tensor.extract_slice ops inside getTiledImplementation, and listing both here tells the framework "these are new, trackable slices, canonicalize them,
    // and consider them as fusion candidates."
    return mlir::TilingResult{{tiledOp}, {tiledOp.getResult()}, {lhsSlice.getDefiningOp(), rhsSlice.getDefiningOp()}};
}

// Where in the full output tensor does this tile's result belong?
// The framework calls it once per tile, right after getTiledImplementation produces the tile's result value, then uses resultOffsets/resultSizes to
// build the tensor.insert_slice that stitches the small tile result back into the correct position of the full-sized output.
// For EwBinary/EwUnaryOp, resultOffsets = offsets; resultSizes = sizes, no transformation at all. 
mlir::LogicalResult EwBinaryOp::getResultTilePosition(mlir::OpBuilder &b, unsigned resultNumber, llvm::ArrayRef<mlir::OpFoldResult> offsets,
                                                      llvm::ArrayRef<mlir::OpFoldResult> sizes, llvm::SmallVector<mlir::OpFoldResult> &resultOffsets, llvm::SmallVector<mlir::OpFoldResult> &resultSizes) {
    // SameOperandsAndResultType: the output tile sits at exactly the same position as the input tiles.
    resultOffsets = llvm::SmallVector<mlir::OpFoldResult>(offsets);
    resultSizes = llvm::SmallVector<mlir::OpFoldResult>(sizes);
    return mlir::success();
}

llvm::FailureOr<llvm::SmallVector<mlir::OpFoldResult>> EwBinaryOp::getTileSizes(mlir::OpBuilder &b, SekiTargetInfo &info) {
    auto lhsType = mlir::cast<mlir::RankedTensorType>(getLhs().getType());
    return llvm::SmallVector<mlir::OpFoldResult>(lhsType.getRank(), b.getIndexAttr(info.getMACRows()));
}

llvm::SmallVector<mlir::seki_hw::HardwareUnit> EwBinaryOp::getRequiredUnits() {
    return {mlir::seki_hw::HardwareUnit::VecEngine};
}

llvm::SmallVector<mlir::seki_hw::HardwareUnit> ReduceOp::getRequiredUnits() {
    return {mlir::seki_hw::HardwareUnit::VecEngine};
}

mlir::LogicalResult CastOp::verify() {
    auto in = mlir::cast<mlir::RankedTensorType>(getInput().getType());
    auto out = mlir::cast<mlir::RankedTensorType>(getOutput().getType());
    // Shape must be identical
    if (in.getShape() != out.getShape())
        return emitOpError("input and output shapes must match");
    if (in.getElementType() == out.getElementType())
        return emitOpError("input and output element types must differ (identity cast is a no-op)");
    return mlir::success();
}

mlir::LogicalResult mlir::seki::FusedComputationOp::verify() {
    mlir::Block &body = getBody().front();

    // block args must match inputs 1:1 in count and type
    if (body.getNumArguments() != getInputs().size())
        return emitOpError("body block argument count (")
              << body.getNumArguments() << ") does not match input count ("
              << getInputs().size() << ")";

    for (auto [idx, arg, input] : llvm::enumerate(body.getArguments(), getInputs())) {
        if (arg.getType() != input.getType())
            return emitOpError("body block argument ") << idx << " type " << arg.getType()
                << " does not match input type " << input.getType();
    }

    // single block must be terminated by seki.yield
    if (!mlir::isa<YieldOp>(body.getTerminator()))
        return emitOpError("body must be terminated by seki.yield");

    return mlir::success();
}

} // namespace mlir::seki
