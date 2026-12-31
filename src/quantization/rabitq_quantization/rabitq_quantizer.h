
// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

#include "impl/transform/pca_transformer.h"
#include "index_common_param.h"
#include "inner_string_params.h"
#include "quantization/quantizer.h"
#include "rabitq_build_row.h"
#include "rabitq_quantizer_parameter.h"

namespace vsag {

[[nodiscard]] inline bool
IsFiniteRaBitQValue(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    constexpr uint32_t k_exponent_mask = 0x7F800000U;
    // Exponent zero (including subnormal values) is finite. Only the all-ones exponent used by
    // infinities and NaNs is rejected; use bits because release builds enable fast-math.
    return (bits & k_exponent_mask) != k_exponent_mask;
}

enum class RaBitQFusedIPPrecision : uint8_t {
    INVALID = 0,
    EXACT = 1,
    APPROXIMATE = 2,
};

// Owned by one encoding task. The rotated vector and per-dimension values are
// also the inputs to the fused affine metadata for the same row.
struct RaBitQEncodeWorkspace {
    explicit RaBitQEncodeWorkspace(Allocator* allocator)
        : pca(allocator), rotated(allocator), normalized(allocator), quantized(allocator) {
    }

    Vector<float> pca;
    Vector<float> rotated;
    Vector<float> normalized;
    Vector<uint8_t> quantized;
};

/** Implement of RaBitQ Quantization, Integrate MRQ (Minimized Residual Quantization) and Extend-RaBitQ
 *
 *  RaBitQ: Supports bit-level quantization
 *  MRQ: Support use residual part of PCA to increase precision
 *  Extend-RaBitQ: Supports multi-bit quantization
 *
 *  Reference:
 *  [1] Jianyang Gao and Cheng Long. 2024. RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search. Proc. ACM Manag. Data 2, 3, Article 167 (June 2024), 27 pages. https://doi.org/10.1145/3654970
 *  [2] Mingyu Yang, Wentao Li, Wei Wang. Fast High-dimensional Approximate Nearest Neighbor Search with Efficient Index Time and Space
 *  [3] Jianyang Gao, Yutong Gou, Yuexuan Xu, Yongyi Yang, Cheng Long, and Raymond Chi-Wing Wong. 2025. Practical and Asymptotically Optimal Quantization of High-Dimensional Vectors in Euclidean Space for Approximate Nearest Neighbor Search. Proc. ACM Manag. Data 3, 3, Article 202 (June 2025), 26 pages. https://doi.org/10.1145/3725413
 *  [4] Hui Li et al. 2026. SAQ: Pushing the Limits of Vector Quantization through Code
 *      Adjustment and Dimension Segmentation. https://arxiv.org/abs/2509.12086
 *
 */
template <MetricType metric = MetricType::METRIC_TYPE_L2SQR>
class RaBitQuantizer : public Quantizer<RaBitQuantizer<metric>> {
public:
    using norm_type = float;
    using error_type = float;
    using sum_type = float;
    // =============================================================================
    //  Construction
    // =============================================================================
    explicit RaBitQuantizer(
        int dim,
        uint64_t pca_dim,
        uint64_t num_bits_per_dim_query,
        uint64_t num_bits_per_dim_base,
        bool use_fht,
        bool use_mrq,
        Allocator* allocator,
        std::string rabitq_version = RaBitQuantizerParameter::DEFAULT_RABITQ_VERSION,
        float rabitq_error_rate = RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
        uint64_t num_bits_per_dim_filter =
            RaBitQuantizerParameter::DEFAULT_RABITQ_BITS_PER_DIM_FILTER,
        bool fast_encode_rabitq = RaBitQuantizerParameter::DEFAULT_FAST_ENCODE_RABITQ,
        uint64_t fast_encode_rabitq_rounds =
            RaBitQuantizerParameter::DEFAULT_FAST_ENCODE_RABITQ_ROUNDS);

    explicit RaBitQuantizer(const RaBitQuantizerParamPtr& param,
                            const IndexCommonParam& common_param);

    explicit RaBitQuantizer(const QuantizerParamPtr& param, const IndexCommonParam& common_param);

    bool
    TrainImpl(const float* data, uint64_t count);
    static constexpr bool TRAINING_ROWS_SUPPORTED = true;
    bool
    CanTrainRowsImpl() const {
        return true;
    }
    void
    ValidateTrainingRowsShapeImpl(const TrainingRows& rows) const {
        if (rows.Dim() != original_dim_ || original_dim_ <= 0 || rows.Count() == 0)
            throw std::invalid_argument("invalid RaBitQ TrainingRows shape");
        if (pca_dim_ != original_dim_ &&
            (rows.Count() < 2 || original_dim_ > INT32_MAX ||
             rows.Count() > static_cast<uint64_t>(PTRDIFF_MAX) / sizeof(float) / original_dim_ ||
             static_cast<uint64_t>(original_dim_) >
                 static_cast<uint64_t>(PTRDIFF_MAX) / sizeof(float) / original_dim_))
            throw std::invalid_argument("invalid RaBitQ PCA TrainingRows span");
    }

    bool
    TrainRowsImpl(const TrainingRows& rows);

    bool
    UsesPcaForTraining() const {
        return pca_dim_ != original_dim_;
    }

    // Finish direct FP32 training from an exactly ordered, unnormalized centroid sum.
    bool
    CanTrainFromCentroidSum() const {
        return not this->is_trained_ and not UsesPcaForTraining() and
               rom_->IsTrainingDataIndependent();
    }

    bool
    TrainFromCentroidSum(const float* sum, uint64_t count);

    // Internal typed-input training. PCA retains the original dense conversion fallback.
    bool
    TrainHalf(const void* data, uint64_t count, DataTypes data_type);

    bool
    ReTrainHalf(const void* data, uint64_t count, DataTypes data_type);

    void
    SetCentroid(const float* centroid);

    // Fused residual clusters differ only by centroid. Reuse the immutable trained transforms
    // instead of retaining one dense dim-by-dim matrix per cluster.
    void
    ShareFusedModelFrom(const RaBitQuantizer& source);
    // =============================================================================
    //  Core Encode / Decode — fundamental Impl overrides
    // =============================================================================
    bool
    EncodeOneImpl(const float* data, uint8_t* codes) const;

    bool
    EncodeBatchImpl(const float* data, uint8_t* codes, uint64_t count);

    bool
    DecodeOneImpl(const uint8_t* codes, float* data);

    bool
    DecodeBatchImpl(const uint8_t* codes, float* data, uint64_t count);
    // =============================================================================
    //  Basic Distance — code-code and query-base Impl overrides
    // =============================================================================
    float
    ComputeImpl(const uint8_t* codes1, const uint8_t* codes2) const;

    float
    ComputeQueryBaseImpl(const uint8_t* query_codes, const uint8_t* base_codes) const;

    float
    RecoverQueryBaseDistance(const uint8_t* query_codes,
                             const uint8_t* base_codes,
                             float ip_bq_estimate) const;
    // =============================================================================
    //  Query Processing — transform query for residual/SIMD computation
    // =============================================================================
    void
    ProcessQueryImpl(const float* query, Computer<RaBitQuantizer>& computer) const;

    [[nodiscard]] uint64_t
    GetResidualQueryTransformSize() const {
        return this->original_dim_;
    }

    void
    TransformResidualQuery(const float* query, float* transformed_query) const;

    void
    ProcessTransformedResidualQuery(const float* transformed_query,
                                    Computer<RaBitQuantizer>& computer) const;

    void
    TransformFusedQuery(const float* query,
                        Vector<float>& transformed_query,
                        float& query_raw_norm,
                        norm_type& mrq_norm_sqr) const;

    void
    ProcessTransformedFusedQuery(const float* transformed_query,
                                 float query_raw_norm,
                                 norm_type mrq_norm_sqr,
                                 Computer<RaBitQuantizer>& computer) const;
    // Native split IP fallback when the raw vector scales make L2 subtraction ill-conditioned.
    bool
    NeedsStableSplitIP(float query_raw_norm, const uint8_t* filter) const;

    bool
    ComputeStableSplitIP(const float* transformed_query,
                         float query_raw_norm,
                         const uint8_t* filter,
                         const uint8_t* supplement,
                         float* distance) const;

    // =============================================================================
    //  HNSW Four-Bit Search — prepare query planes and compute distances
    //  (compatibility path for HNSW-style fused codes)
    // =============================================================================
    void
    PrepareHnswFourBitQuery(const float* transformed_query,
                            Vector<uint8_t>& query_planes,
                            float& delta,
                            float& vl,
                            float& query_sum) const;

    void
    EncodeHnswOneBitMetadata(const float* data, uint8_t* one_bit_code) const;

    bool
    EncodeHnswSupplement(const float* data, uint8_t* supplement_code) const;

    void
    ComputeHnswCentroidTerms(const float* transformed_query, float& g_add, float& g_error) const;

    bool
    ComputeHnswOneBit(
        const uint8_t* query_planes,
        float query_delta,
        float query_vl,
        float query_sum,
        float g_add,
        float g_error,
        const uint8_t* one_bit_code,
        const uint8_t* supplement_code,
        float* distance,
        float* lower_bound,
        float* filter_inner_product,
        float runtime_rabitq_error_rate = std::numeric_limits<float>::quiet_NaN()) const;

    bool
    ComputeHnswFull(const float* transformed_query,
                    float query_sum,
                    float g_add,
                    float g_error,
                    const uint8_t* one_bit_code,
                    const uint8_t* supplement_code,
                    float filter_inner_product,
                    float* distance,
                    float* lower_bound) const;
    // =============================================================================
    //  Fused Affine Metadata — encode/decode with per-cluster affine
    //  coefficients for RaBitQ fused (split) storage
    // =============================================================================
    // Replaces the native split metadata in-place with fused affine coefficients.
    // The x/y plane payload and the record sizes are unchanged.
    bool
    EncodeFusedAffineMetadata(const float* data,
                              uint8_t* one_bit_code,
                              uint8_t* supplement_code) const;

    bool
    EncodeFusedBuildRow(const float* data,
                        uint8_t* scalar,
                        uint64_t& sum,
                        RaBitQFusedBuildMeta& meta) const;

    void
    PackFusedBuildRow(const uint8_t* scalar,
                      const RaBitQFusedBuildMeta& meta,
                      uint8_t* filter,
                      uint8_t* supplement) const;

    bool
    EncodeFusedAffineSplit(const float* data,
                           uint8_t* filter,
                           uint8_t* supplement,
                           RaBitQEncodeWorkspace& workspace) const;

    // Projection coefficients and a strict residual bound reuse unused affine metadata.
    void
    PrepareFusedRefinementBounds(uint8_t* one_bit_code, uint8_t* supplement_code) const;

    // Reconstructs the stored vector. `apply_inverse_rotation == false` stops after the
    // rotated-domain reconstruction; the result is then the inverse-rotation preimage, which
    // is what pairwise distances need.
    bool
    DecodeFusedSplitCode(const uint8_t* one_bit_code,
                         const uint8_t* supplement_code,
                         bool legacy_hnsw_codec,
                         float* data,
                         bool apply_inverse_rotation = true) const;
    // =============================================================================
    //  Fused Pair Distance — pairwise IP/L2 in code domain
    //  (used by IVF centroid-aware distance; avoids full reconstruction)
    // =============================================================================
    // Pairwise inner product of two fused codes evaluated in the code domain. With
    // v = centroid + residual_scale * (code - full_center),
    //   <v1,v2> = <c1,c2> + a2*(<c1,code2> - c0*S(c1)) + a1*(<code1,c2> - c0*S(c2))
    //             + a1*a2*(<code1,code2> - c0*(K1+K2) + c0^2*dim)
    // so only an integer code-code inner product and two float-code inner products are needed
    // instead of reconstructing two float vectors. The caller supplies the per-cluster constants
    // (centroid sums and the centroid pair inner product). Returns false when the fused storage
    // does not use the HNSW-compatible 1 + 7 codec, in which case the reconstruction path must
    // be used.
    bool
    ComputeFusedPairIP(const uint8_t* one_bit_code1,
                       const uint8_t* supplement_code1,
                       const float* centroid1,
                       float centroid1_sum,
                       const uint8_t* one_bit_code2,
                       const uint8_t* supplement_code2,
                       const float* centroid2,
                       float centroid2_sum,
                       float centroid_pair_ip,
                       float* distance) const;

    // L2 pair distance in the difference form, i.e. no per-code norm is needed:
    //   |v1-v2|^2 = |c1-c2|^2 + 2*a1*<c1-c2,w1> - 2*a2*<c1-c2,w2>
    //               + a1^2*|w1|^2 + a2^2*|w2|^2 - 2*a1*a2*<w1,w2>
    // with w = code - 127.5 and v = centroid + residual_scale * w. Everything but the two
    // float-code inner products is exact integer arithmetic over the codes, so nothing has to be
    // stored per code. When both codes belong to the same cluster c1 == c2, the centroid terms
    // vanish and `centroid_diff` may be null.
    bool
    ComputeFusedPairL2Difference(const uint8_t* one_bit_code1,
                                 const uint8_t* supplement_code1,
                                 const uint8_t* one_bit_code2,
                                 const uint8_t* supplement_code2,
                                 float centroid_diff_sq,
                                 float centroid_diff_sum,
                                 const float* centroid_diff,
                                 float* distance) const;

    bool
    ComputeFusedAffineFilter(const float* transformed_query,
                             const uint8_t* query_planes,
                             float query_delta,
                             float query_vl,
                             float query_sum,
                             float g_add,
                             float g_error,
                             const uint8_t* one_bit_code,
                             float runtime_rabitq_error_rate,
                             float* distance,
                             float* lower_bound,
                             float* centered_filter_inner_product,
                             RaBitQFusedIPPrecision* precision,
                             bool packed_filter = false) const;

    bool
    ComputeFusedAffineFullWithFilterIP(const float* transformed_query,
                                       float query_sum,
                                       float g_add,
                                       const uint8_t* one_bit_code,
                                       const uint8_t* supplement_code,
                                       float exact_centered_filter_inner_product,
                                       float* distance) const;

    bool
    ComputeFusedAffineFullDirect(const float* transformed_query,
                                 float query_sum,
                                 float g_add,
                                 const uint8_t* one_bit_code,
                                 const uint8_t* supplement_code,
                                 float* distance,
                                 bool packed_filter = false) const;
    // =============================================================================
    //  Quantizer Framework — CRTP Impl hooks for the generic pipeline
    // =============================================================================
    [[nodiscard]] float
    DefaultRaBitQErrorRate() const {
        return rabitq_error_rate_;
    }

    void
    ComputeDistImpl(Computer<RaBitQuantizer>& computer, const uint8_t* codes, float* dists) const;

    void
    ComputeDistsBatch4Impl(Computer<RaBitQuantizer>& computer,
                           const uint8_t* codes1,
                           const uint8_t* codes2,
                           const uint8_t* codes3,
                           const uint8_t* codes4,
                           float& dist1,
                           float& dist2,
                           float& dist3,
                           float& dist4) const;

    void
    ScanBatchDistImpl(Computer<RaBitQuantizer<metric>>& computer,
                      uint64_t count,
                      const uint8_t* codes,
                      float* dists) const;

    void
    ReleaseComputerImpl(Computer<RaBitQuantizer<metric>>& computer) const;

    void
    SerializeImpl(StreamWriter& writer);

    // Load only when the serialized model matches the configured dimension and code layout.
    void
    DeserializeChecked(StreamReader& reader);

    void
    DeserializeImpl(StreamReader& reader);

    [[nodiscard]] std::string
    NameImpl() const {
        return QUANTIZATION_TYPE_VALUE_RABITQ;
    }

public:
    // =============================================================================
    //  SQ (Scalar Query) Encoding — SQ4/SQ8 query quantization helpers
    // =============================================================================
    // query sq4 related
    void
    ReOrderSQ4(const uint8_t* input, uint8_t* output) const;

    void
    RecoverOrderSQ4(const uint8_t* output, uint8_t* input) const;

    void
    EncodeSQ(const float* normed_data,
             uint8_t* quantized_data,
             float& upper_bound,
             float& lower_bound,
             float& delta,
             sum_type& query_sum) const;
    void
    DecodeSQ(const uint8_t* codes,
             float* data,
             const float upper_bound,
             const float lower_bound) const;

    void
    ReOrderSQ(const uint8_t* quantized_data, uint8_t* reorder_data) const;

    void
    RecoverOrderSQ(const uint8_t* output, uint8_t* input) const;

public:
    // =============================================================================
    //  Base Multi-Bit & Scalar Code — Extend-RaBitQ, scalar code build,
    //  split/merge code storage
    // =============================================================================
    // base multi-bit related
    void
    EncodeExtendRaBitQ(const float* o_prime, uint8_t* code, float& y_norm) const;
    void
    FastEncodeRaBitQ(const float* o_prime, uint8_t* code, float& y_norm) const;

    void
    PackIntoPlanes(const uint8_t* src, uint8_t* dst) const;

    float
    RaBitQFloatSQIPByPlanes(const float* query, const uint8_t* planes, float query_sum) const;

    float
    RaBitQFloatSQIPBySplitCode(const float* query,
                               const uint8_t* one_bit_code,
                               const uint8_t* supplement_code) const;

    float
    RaBitQFloatSQIPBySplitCode(const float* query,
                               const uint8_t* filter_code,
                               const uint8_t* supplement_code,
                               uint32_t filter_bits,
                               uint32_t supplement_bits,
                               float query_sum) const;

    [[nodiscard]] uint64_t
    StoredPlaneIndex(uint32_t logical_bit) const;

    [[nodiscard]] const uint8_t*
    GetStoredPlane(const uint8_t* planes, uint32_t logical_bit, uint64_t plane_bytes) const;

    [[nodiscard]] uint8_t*
    GetStoredPlane(uint8_t* planes, uint32_t logical_bit, uint64_t plane_bytes) const;

    [[nodiscard]] bool
    SupportSplitCodeStorage() const;

    [[nodiscard]] bool
    SupportScalarCodeBuild() const {
        return SupportSplitCodeStorage() and fast_encode_rabitq_ and num_bits_per_dim_base_ > 1;
    }

    RaBitQBuildRow
    GetBuildRow(const uint8_t* record, uint64_t sum) const {
        const auto read = [&](uint64_t offset) {
            float value;
            std::memcpy(&value,
                        record + ScalarCodeMetaOffset() + (offset - CodeMetaOffset()),
                        sizeof(value));
            return value;
        };
        float raw_norm = 0;
        if constexpr (metric != MetricType::METRIC_TYPE_L2SQR) {
            raw_norm = read(offset_raw_norm_);
        }
        return {record,
                centroid_.data(),
                static_cast<uint32_t>(sum),
                read(offset_norm_),
                read(offset_norm_code_),
                raw_norm};
    }

    [[nodiscard]] uint64_t
    ScalarCodeMetaOffset() const;

    [[nodiscard]] uint64_t
    GetScalarCodeSize() const;

    // Decode a persisted code into the same scalar representation used during Build.
    uint64_t
    UnpackScalarCode(const uint8_t* codes, uint8_t* scalar_code) const {
        return this->unpack_scalar_code(codes, scalar_code);
    }

    uint64_t
    UnpackSplitScalarCode(const uint8_t* filter, const uint8_t* supplement, uint8_t* scalar) const;

    bool
    EncodeOneToScalarCode(const float* data, uint8_t* scalar_code, uint64_t& code_sum) const;

    void
    PackScalarCode(const uint8_t* scalar_code, uint8_t* full_code) const;

    void
    PackScalarCodeToSplitCode(const uint8_t* scalar_code,
                              uint8_t* one_bit_code,
                              uint8_t* supplement_code) const;

    void
    ComputeDistWithScalarCode(Computer<RaBitQuantizer>& computer,
                              const uint8_t* scalar_code,
                              float* dist) const;

    [[nodiscard]] float
    ComputeScalarCodesDistance(const uint8_t* scalar_code1,
                               uint64_t code_sum1,
                               const uint8_t* scalar_code2,
                               uint64_t code_sum2) const;

    [[nodiscard]] uint64_t
    GetOneBitCodeSize() const;

    [[nodiscard]] uint64_t
    GetSupplementCodeSize() const;

    void
    SplitCode(const uint8_t* full_code, uint8_t* one_bit_code, uint8_t* supplement_code) const;

    void
    MergeSplitCode(const uint8_t* one_bit_code,
                   const uint8_t* supplement_code,
                   uint8_t* full_code) const;
    // =============================================================================
    //  FastScan32 Batch Acceleration — 32-code block packing, query
    //  preparation, and high-accuracy batch distance computation
    // =============================================================================
    static constexpr uint64_t FASTSCAN_BATCH_SIZE = 32;
    static constexpr uint64_t FASTSCAN_MAX_FILTER_BITS = 3;

    [[nodiscard]] bool
    SupportFastScan32() const;

    [[nodiscard]] uint64_t
    GetFastScan32BlockSize() const;

    [[nodiscard]] uint64_t
    GetFastScan32LookupSize() const;

    [[nodiscard]] uint64_t
    GetFastScan32HighAccLookupSize() const;

    void
    PackageFastScan32(const uint8_t* one_bit_codes, uint64_t valid_size, uint8_t* block) const;
    void
    PackageFastScan32Residual(const uint8_t* one_bit_codes,
                              const float* transformed_centroid,
                              uint64_t valid_size,
                              uint8_t* block) const;

    void
    SetFastScan32Code(const uint8_t* one_bit_code, uint64_t index_in_block, uint8_t* block) const;
    void
    SetFastScan32ResidualCode(const uint8_t* one_bit_code,
                              const float* transformed_centroid,
                              uint64_t index_in_block,
                              uint8_t* block) const;

    void
    UnpackFastScan32Code(const uint8_t* block,
                         uint64_t index_in_block,
                         uint8_t* one_bit_code) const;

    void
    PrepareFastScan32HighAccQuery(Computer<RaBitQuantizer>& computer,
                                  uint8_t* lookup_table,
                                  float* deltas,
                                  float* sum_vls,
                                  float& query_sum,
                                  uint64_t* random_state = nullptr) const;

    void
    ComputeDistsWithFastScan32HighAccBatch(Computer<RaBitQuantizer>& computer,
                                           const uint8_t* blocks,
                                           uint64_t total_size,
                                           const uint8_t* lookup_table,
                                           const float* deltas,
                                           const float* sum_vls,
                                           float query_sum,
                                           float* dists,
                                           uint32_t* computed_masks,
                                           float* filter_inner_products = nullptr) const;

    void
    ComputeDistsWithFastScan32SharedResidualHighAccBatch(
        Computer<RaBitQuantizer>& computer,
        const uint8_t* blocks,
        uint64_t total_size,
        const uint8_t* lookup_table,
        const float* deltas,
        const float* sum_vls,
        float query_sum,
        float query_bucket_norm_sqr,
        float* dists,
        uint32_t* computed_masks,
        float* filter_inner_products = nullptr) const;

    bool
    RecoverFastScan32OriginalQueryFilterInnerProduct(Computer<RaBitQuantizer>& original_computer,
                                                     const uint8_t* block,
                                                     uint64_t index_in_block,
                                                     float shared_filter_inner_product,
                                                     float* original_filter_inner_product) const;

    bool
    ComputeResidualFullFactor(const uint8_t* filter_code,
                              const uint8_t* supplement_code,
                              const float* transformed_centroid,
                              float* full_add) const;

    bool
    // [reorder-stage] Consumes the already-recovered original (non-FastScan)
    // filter IP (recovered by RecoverFastScan32OriginalQueryFilterInnerProduct
    // above) and builds the full x+y distance.
    ComputeDistWithSplitCodeAndOriginalQueryFilterInnerProduct(
        Computer<RaBitQuantizer>& original_computer,
        const uint8_t* supplement_code,
        float original_filter_inner_product,
        float full_add,
        float query_bucket_norm_sqr,
        float* dist) const;

    [[nodiscard]] float
    ComputeTransformedResidualQueryNormSqr(const float* transformed_query) const;

    // =============================================================================
    //  Distance Computation — One-Bit Lower Bound (filter stage)
    //  Coarse x-bit estimates and optional lower bounds for graph traversal.
    // =============================================================================
    bool
    // [filter-stage] Coarse x-bit estimate for fast traversal pruning.
    // Writes the estimate to *dists and, when non-null, the pruning-safe
    // lower bound to *lower_bound; use before the reorder stage.
    ComputeDistWithOneBitLowerBound(
        Computer<RaBitQuantizer>& computer,
        const uint8_t* one_bit_code,
        float* dists,
        float* lower_bound,
        float runtime_rabitq_error_rate = std::numeric_limits<float>::quiet_NaN(),
        float* filter_inner_product = nullptr,
        bool lane_packed = false) const;

    // Same coarse x-bit estimate as ComputeDistWithOneBitLowerBound(). When the
    // filter-stage inner product is exact, it is returned for direct split
    // reranking. The x=1 four-bit traversal estimate is approximate, so that
    // mode returns NaN and requires the full path to rescan the x-bit code.
    bool
    // [filter-stage] Same as above, but also returns the exact filter
    // inner product in *filter_inner_product for later split-code re-ranking.
    ComputeDistWithOneBitLowerBoundAndFilterIP(
        Computer<RaBitQuantizer>& computer,
        const uint8_t* one_bit_code,
        float* dists,
        float* lower_bound,
        float* filter_inner_product,
        float runtime_rabitq_error_rate = std::numeric_limits<float>::quiet_NaN(),
        bool lane_packed = false) const;

    // [filter-stage] Use batch kernels for L2/IP with 1-4 filter bits and split-code storage.
    // Other metrics or bit widths use four per-code calls. For L2/IP with 1-4 filter bits but
    // without split-code storage, all four computed flags are set to false.
    void
    ComputeDistsWithOneBitLowerBoundBatch4(
        Computer<RaBitQuantizer>& computer,
        const uint8_t* one_bit_code1,
        const uint8_t* one_bit_code2,
        const uint8_t* one_bit_code3,
        const uint8_t* one_bit_code4,
        float& dist1,
        float& dist2,
        float& dist3,
        float& dist4,
        float* lower_bound1,
        float* lower_bound2,
        float* lower_bound3,
        float* lower_bound4,
        bool& computed1,
        bool& computed2,
        bool& computed3,
        bool& computed4,
        float runtime_rabitq_error_rate = std::numeric_limits<float>::quiet_NaN(),
        bool lane_packed = false) const;
    // =============================================================================
    //  Distance Computation — Split-Code Full Distance (reorder stage)
    //  Full x+y distance from split (filter + supplement) codes.
    //  Use these after the filter stage has narrowed the candidate set.
    // =============================================================================
    bool
    // [reorder-stage] Full x+y distance from scratch.
    // Use when the filter-stage distance is unavailable (e.g. brute-force).
    ComputeDistWithSplitCode(Computer<RaBitQuantizer>& computer,
                             const uint8_t* one_bit_code,
                             const uint8_t* supplement_code,
                             float* dists,
                             bool lane_packed = false) const;

    bool
    SupportsSplitQuery4() const;
    // Requires SupportsSplitQuery4() and four non-stable queries sharing one document token.
    // On failure the caller must recompute all four rows.
    bool
    ComputeSplitQuery4(Computer<RaBitQuantizer>* const* computers,
                       const uint8_t* filter,
                       const uint8_t* supplement,
                       float* distances) const;

    // Computes the full x+y split distance from the raw x-bit inner product emitted by
    // ComputeDistWithOneBitLowerBound(). Only the y-bit supplement record is required.
    // [reorder-stage] Full distance from a pre-computed filter inner
    // product. Scans only y-bit supplement (cheaper than full split).
    bool
    ComputeDistWithSplitCodeAndFilterInnerProduct(Computer<RaBitQuantizer>& computer,
                                                  const uint8_t* supplement_code,
                                                  float filter_inner_product,
                                                  float* dists) const;

    // Computes the full x+y split distance while reusing the filter-stage distance.
    // `filter_dist` is the exact x-bit distance already produced by
    // ComputeDistWithOneBitLowerBound(); it is not a lower bound and not the final
    // x+y distance. Passing it here lets the reorder path scan only the y-bit
    // supplement planes instead of rescanning the x-bit filter planes. The
    // x=1 four-bit traversal estimate is rejected because it is approximate.
    // [reorder-stage] Full distance from the exact filter-stage distance.
    // Also scans only y-bit supplement. Rejected for x=1 four-bit
    // because its filter estimate is approximate, not exact.
    bool
    ComputeDistWithSplitCodeAndFilterDist(Computer<RaBitQuantizer>& computer,
                                          const uint8_t* one_bit_code,
                                          const uint8_t* supplement_code,
                                          float filter_dist,
                                          float* dists) const;

    // [reorder-stage] Same as above but uses filter IP instead of distance.
    // Use when retaining the filter IP is cheaper than the filter distance.
    bool
    ComputeDistWithSplitCodeAndFilterIP(Computer<RaBitQuantizer>& computer,
                                        const uint8_t* one_bit_code,
                                        const uint8_t* supplement_code,
                                        float filter_inner_product,
                                        float* dists) const;
    // =============================================================================
    //  Code Layout & Metadata — offset queries for code/supplement/norm fields
    // =============================================================================
    [[nodiscard]] uint64_t
    OneBitRecordNormOffset() const;

    [[nodiscard]] uint64_t
    OneBitRecordLowBoundErrorOffset() const;

    [[nodiscard]] uint64_t
    OneBitRecordOneBitErrorOffset() const;

    [[nodiscard]] uint64_t
    OneBitRecordMrqNormOffset() const;

    [[nodiscard]] uint64_t
    OneBitRecordRawNormOffset() const;

    [[nodiscard]] uint64_t
    OneBitRecordSize() const;

    [[nodiscard]] uint64_t
    PlaneBytes() const;

    [[nodiscard]] uint64_t
    CodePlanesSize() const;

    [[nodiscard]] uint64_t
    CodeMetaOffset() const;

    [[nodiscard]] uint64_t
    SupplementPlanesSize() const;

    [[nodiscard]] uint32_t
    FilterBits() const;

    [[nodiscard]] uint32_t
    ReorderBits() const;

    [[nodiscard]] uint64_t
    FilterPlanesSize() const;

    [[nodiscard]] bool
    HasMultiBitFilter() const;

    [[nodiscard]] uint64_t
    OneBitRecordNormCodeOffset() const;

    [[nodiscard]] uint64_t
    SupplementMetaOffset() const;

    [[nodiscard]] uint64_t
    SupplementErrorOffset() const;

    [[nodiscard]] uint64_t
    AlignCodeField(uint64_t size) const;
    // =============================================================================
    //  Private — Internal Methods
    // =============================================================================
private:
    bool
    finish_split_distance(const uint8_t* query,
                          const uint8_t* supplement_code,
                          float ip_bq_estimate,
                          float* dists) const;

    bool
    finish_training(const float* rotation_input, uint64_t count);

    bool
    uses_pca_norms() const;

    bool
    uses_versioned_norms() const;

    bool
    use_true_residual() const;

    void
    refresh_pca_origin();

    float
    reconstruction_norm(const float* input, const float* projected) const;

    struct DistanceNorms {
        float residual;
        float raw{0.0F};
        float mrq_sq{0.0F};
    };

    float
    reconstruct_distance(const DistanceNorms& base,
                         const DistanceNorms& query,
                         float numerator,
                         float correction) const;

    struct FastScan32Layout {
        uint64_t packed_size{0};
        uint64_t metadata_record_offset{0};
        uint64_t metadata_record_size{0};

        [[nodiscard]] uint64_t
        BlockSize() const {
            return packed_size + (metadata_record_size + 2 * sizeof(float)) * FASTSCAN_BATCH_SIZE;
        }

        [[nodiscard]] uint64_t
        MetadataFieldOffset(uint64_t record_offset) const {
            return ResidualScaleOffset() + sizeof(float) * FASTSCAN_BATCH_SIZE +
                   (record_offset - metadata_record_offset) * FASTSCAN_BATCH_SIZE;
        }

        [[nodiscard]] uint64_t
        ResidualAddOffset() const {
            return packed_size;
        }

        [[nodiscard]] uint64_t
        ResidualScaleOffset() const {
            return ResidualAddOffset() + sizeof(float) * FASTSCAN_BATCH_SIZE;
        }
    };

    [[nodiscard]] FastScan32Layout
    get_fast_scan32_layout() const;

    void
    compute_fast_scan32_residual_factors(const uint8_t* one_bit_code,
                                         const float* transformed_centroid,
                                         float& f_add,
                                         float& f_scale) const;

    void
    compute_dists_with_fast_scan32_lookup_sums(Computer<RaBitQuantizer>& computer,
                                               const uint8_t* block,
                                               const float* lookup_sums,
                                               float query_sum,
                                               float* dists,
                                               bool* computed,
                                               uint64_t valid_size,
                                               float runtime_rabitq_error_rate,
                                               float* lower_bounds,
                                               float* filter_inner_products) const;

    bool
    finalize_split_code_distance_with_filter_inner_product(Computer<RaBitQuantizer>& computer,
                                                           const uint8_t* supplement_code,
                                                           float filter_inner_product,
                                                           float supplement_inner_product,
                                                           float* dists) const;

    bool
    compute_fused_exact_centered_filter_ip(const float* transformed_query,
                                           const uint8_t* one_bit_code,
                                           float* centered_filter_inner_product,
                                           bool packed_filter = false) const;

    bool
    encode_one_internal(const float* data,
                        uint8_t* codes,
                        uint8_t* scalar_code,
                        uint64_t* code_sum,
                        RaBitQEncodeWorkspace& workspace) const;

    // Every forward rotation of this quantizer goes through rom_->TransformBatch, whose rows
    // depend only on their own vector. A vector therefore rotates to the same bits for its code,
    // its fused metadata, an EncodeBatch block, or as a query or centroid.
    void
    rotate_one(const float* input, float* output) const;

    uint8_t*
    metadata_destination(uint8_t* codes,
                         uint8_t* build_scalar_code,
                         uint64_t full_code_offset) const;

    // The part of encode_one_internal after the rotation: transformed_data is the rotated
    // (PCA-reduced) input, and the outputs must already be cleared.
    bool
    encode_rotated(const float* data,
                   const float* transformed_data,
                   uint8_t* codes,
                   uint8_t* build_scalar_code,
                   uint64_t* code_sum,
                   RaBitQEncodeWorkspace& workspace) const;

    // Vectors rotated per TransformBatch call in EncodeBatchImpl, bounding its scratch buffer.
    static constexpr uint64_t ENCODE_BATCH_ROTATE_ROWS = 256;

    void
    copy_split_metadata(const uint8_t* scalar_code,
                        uint8_t* one_bit_code,
                        uint8_t* supplement_code) const;

    void
    write_hnsw_filter_metadata(const float* transformed_data, uint8_t* one_bit_code) const;

    bool
    encode_hnsw_supplement(const float* transformed_data,
                           uint8_t* supplement_code,
                           uint8_t* scalar) const;

    void
    pack_hnsw_supplement(const uint8_t* ex_codes, uint8_t* supplement_code) const;

    bool
    write_fused_affine_metadata(const float* transformed_data,
                                const uint8_t* quantized,
                                float mrq_norm_sqr,
                                uint8_t* one_bit_code,
                                uint8_t* supplement_code,
                                bool codes_packed = true) const;

    uint64_t
    unpack_scalar_planes(const std::array<const uint8_t*, 8>& planes,
                         const uint8_t* metadata,
                         uint8_t* scalar) const;

    uint64_t
    unpack_scalar_code(const uint8_t* codes, uint8_t* scalar_code) const;

    struct SplitLayout {
        bool is_split{false};
        bool has_multi_bit_filter{false};
        uint32_t filter_bits{1};
        uint32_t reorder_bits{0};
        uint64_t plane_bytes{0};
        uint64_t code_planes_size{0};
        uint64_t code_meta_offset{0};
        uint64_t code_meta_size{0};
        uint64_t filter_planes_size{0};
        uint64_t supplement_planes_size{0};
        uint64_t supplement_meta_offset{0};
        uint64_t one_bit_record_norm_offset{0};
        uint64_t one_bit_record_norm_code_offset{0};
        uint64_t one_bit_record_mrq_norm_offset{0};
        uint64_t one_bit_record_raw_norm_offset{0};
        uint64_t one_bit_record_low_bound_error_offset{0};
        uint64_t one_bit_record_one_bit_error_offset{0};
        uint64_t one_bit_record_size{0};
        uint64_t one_bit_code_size{0};
        uint64_t supplement_code_size{0};
        uint64_t supplement_norm_code_offset{0};
        uint64_t supplement_norm_offset{0};
        uint64_t supplement_error_offset{0};
        uint64_t supplement_mrq_norm_offset{0};
        uint64_t supplement_raw_norm_offset{0};
        std::array<uint64_t, 8> sequential_plane_offsets{};
        std::array<uint64_t, 8> stored_plane_indices{};
        std::array<uint64_t, 8> stored_plane_offsets{};
    };

    void
    refresh_split_layout(bool is_split);

    [[nodiscard]] norm_type
    compute_scalar_code_norm(const uint8_t* scalar_codes,
                             uint32_t code_bits,
                             uint32_t dropped_bits) const;

    [[nodiscard]] norm_type
    compute_filter_code_norm(const uint8_t* filter_code, uint32_t filter_bits) const;
    // =============================================================================
    //  Member Variables
    // =============================================================================
    // bit related
    uint64_t num_bits_per_dim_query_{32};
    uint32_t num_bits_per_dim_base_{1};
    uint32_t num_bits_per_dim_filter_{RaBitQuantizerParameter::DEFAULT_RABITQ_BITS_PER_DIM_FILTER};

    // compute related
    bool fast_encode_rabitq_{RaBitQuantizerParameter::DEFAULT_FAST_ENCODE_RABITQ};
    uint64_t fast_encode_rabitq_rounds_{RaBitQuantizerParameter::DEFAULT_FAST_ENCODE_RABITQ_ROUNDS};
    float inv_sqrt_d_{0.0F};
    std::string rabitq_version_{RaBitQuantizerParameter::DEFAULT_RABITQ_VERSION};
    float rabitq_error_rate_{RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE};

    // random projection related
    bool use_fht_{false};
    std::shared_ptr<VectorTransformer> rom_;
    std::vector<float> centroid_;  // TODO(ZXY): use centroids (e.g., IVF or Graph) outside

    // pca related
    std::shared_ptr<PCATransformer> pca_;
    std::uint64_t original_dim_{0};
    std::uint64_t pca_dim_{0};
    bool use_mrq_{false};
    bool legacy_norms_{false};
    Vector<float> pca_origin_{this->allocator_};

    /***
     * query layout: sq-code(required) + lower_bound(sq4) + delta(sq4) + sum(sq4 or extend_rabitq) + norm(required) + mrq_norm(required)
     */
    uint64_t aligned_dim_{0};
    uint64_t query_offset_lb_{0};
    uint64_t query_offset_delta_{0};
    uint64_t query_offset_sum_{0};
    uint64_t query_offset_norm_{0};
    uint64_t query_offset_mrq_norm_{0};
    uint64_t query_offset_raw_norm_{0};
    /***
     * code layout: bq-code(required) + norm(required) + error(required) + offset_norm_code(extend_rabitq) + sum(sq4) + mrq_norm(required)
     */
    uint64_t offset_code_{0};
    uint64_t offset_norm_{0};
    uint64_t offset_error_{0};
    uint64_t offset_norm_code_{0};
    uint64_t offset_sum_{0};
    uint64_t offset_mrq_norm_{0};
    uint64_t offset_raw_norm_{0};
    uint64_t offset_low_bound_error_{0};
    uint64_t offset_one_bit_error_{0};
    SplitLayout split_layout_{};
};

}  // namespace vsag
