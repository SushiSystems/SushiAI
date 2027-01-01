/**************************************************************************/
/* builder.hpp                                                            */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                 SushiAI                                */
/*                 https://github.com/SushiSystems/SushiAI                */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/*                                                                        */
/* Licensed under the Apache License, Version 2.0 (the "License"); you    */
/* may not use this file except in compliance with the License. You may   */
/* obtain a copy of the License at                                        */
/*                                                                        */
/*     https://www.apache.org/licenses/LICENSE-2.0                        */
/*                                                                        */
/* Unless required by applicable law or agreed to in writing, software    */
/* distributed under the License is distributed on an "AS IS" BASIS,      */
/* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or        */
/* implied. See the License for the specific language governing           */
/* permissions and limitations under the License.                         */
/**************************************************************************/

/**
 * @file builder.hpp
 * @brief Declares the GraphBuilder class and shape-inferring node emitters.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <SushiRuntime/core/span.hpp>
#include <SushiLog/text/text_format.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/anchor_slot.hpp>
#include <SushiAI/graph/fake_quant_grid.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/traced.hpp>

namespace SushiAI
{
    namespace Graph
    {
        /**
         * @struct ConvGeometry
         * @brief Defines a 2-D window geometry in eight configuration slots.
         */
        struct ConvGeometry
        {
            int64_t kernel_h = 1;   /**< @brief Window height, in taps. */
            int64_t kernel_w = 1;   /**< @brief Window width, in taps. */
            int64_t stride_h = 1;   /**< @brief Vertical step between windows. */
            int64_t stride_w = 1;   /**< @brief Horizontal step between windows. */
            int64_t dilation_h = 1; /**< @brief Vertical spacing between taps. */
            int64_t dilation_w = 1; /**< @brief Horizontal spacing between taps. */
            int64_t pad_top = 0;    /**< @brief Rows of zeros above the input. */
            int64_t pad_left = 0;   /**< @brief Columns of zeros left of the input. */
        };

        /**
         * @brief Computes the output extent along one convolution axis.
         * @param stride Step between windows; must be positive.
         * @param kernel Number of taps; must be positive.
         * @param dilation Spacing between taps; must be positive.
         * @return The output extent, or 0 when the window does not fit.
         */
        constexpr int64_t output_extent(int64_t in, int64_t pad_before, int64_t pad_after,
                                        int64_t dilation, int64_t kernel,
                                        int64_t stride) noexcept
        {
            if (stride <= 0 || kernel <= 0 || dilation <= 0) return 0;
            const int64_t covered = dilation * (kernel - 1) + 1;
            const int64_t padded = in + pad_before + pad_after;
            if (padded < covered) return 0;
            return (padded - covered) / stride + 1;
        }

        /** @brief Holds the height and the width a spatial operation yields. */
        struct SpatialExtents
        {
            int64_t height = 0; /**< @brief Extent along the height axis. */
            int64_t width = 0;  /**< @brief Extent along the width axis. */
        };

        /**
         * @brief Computes the extents a window yields over a height by width input.
         * @param height Input height, padded above and below by the geometry's top pad.
         * @param width Input width, padded left and right by the geometry's left pad.
         * @return The number of window rows and of window columns, both positive, or
         *         InvalidDescription for a kernel, stride or dilation below one, a negative
         *         padding or a window the padded input does not hold.
         */
        [[nodiscard]] Result<SpatialExtents> window_extents(int64_t height, int64_t width,
                                                            const ConvGeometry& g) noexcept;

        /**
         * @brief Computes the extents UPSAMPLE2D yields from a height by width input.
         * @return The scaled height and width, or InvalidDescription for a scale below one or
         *         a product beyond 64 bits.
         */
        [[nodiscard]] Result<SpatialExtents> upsampled_extents(int64_t height, int64_t width,
                                                               int64_t scale_h, int64_t scale_w) noexcept;

        /**
         * @brief Tells whether LEAKY_RELU and its gradient accept @p slope.
         * @return True when @p slope lies strictly inside (0, 1), compared in double.
         */
        [[nodiscard]] bool is_legal_leaky_relu_slope(double slope) noexcept;

        /**
         * @struct PoolResult
         * @brief Holds pooled tensor output and argmax indices.
         */
        struct PoolResult
        {
            ValueID output;   /**< @brief The pooled @c [N,H_o,W_o,C] value. */
            ValueID indices;  /**< @brief The INT64 argmax, same shape. */
        };

        /**
         * @struct BatchNormResult
         * @brief Holds normalised output tensor and saved batch statistics.
         */
        struct BatchNormResult
        {
            ValueID output;         /**< @brief The normalised [N,H,W,C] value. */
            ValueID saved_mean;     /**< @brief The batch mean, [C]. */
            ValueID saved_inv_std;  /**< @brief 1/sqrt(var + eps), [C]. */
            ValueID batch_variance; /**< @brief The biased batch variance before epsilon, [C]. */
        };

        /** @brief Holds the per-channel scale and shift BATCHNORM_FOLD yields. */
        struct BatchNormFold
        {
            ValueID scale;  /**< @brief Holds gamma / sqrt(variance + epsilon), [C]. */
            ValueID shift;  /**< @brief Holds beta - mean * scale, [C]. */
        };

        /**
         * @struct BatchNormGrads
         * @brief Holds the three gradients produced by batch normalisation backward.
         */
        struct BatchNormGrads
        {
            ValueID dx;      /**< @brief The [N,H,W,C] input gradient. */
            ValueID dgamma;  /**< @brief The [C] scale gradient. */
            ValueID dbeta;   /**< @brief The [C] shift gradient. */
        };

        /** @brief Names what the box terms of a level read, boxes as x1 y1 x2 y2 in grid units. */
        struct FreeBoxValues
        {
            ValueID boxes = K_NO_VALUE;       /**< `[B, H, W, 4 * bins]` logits or distances. */
            ValueID mask = K_NO_VALUE;        /**< `[B, H, W, 4]`; 0 where no box is assigned. */
            ValueID weight = K_NO_VALUE;      /**< `[B, H, W, 1]` weight of a box. */
            ValueID targets = K_NO_VALUE;     /**< `[B, H, W, 4]` assigned boxes. */
            ValueID points = K_NO_VALUE;      /**< `[B, H, W, 2]` anchor points. */
            ValueID bin_weights = K_NO_VALUE; /**< As boxes; absent for one bin a side. */
        };

        /** @brief Holds the two `[1]` sums FREE_BOX_LOSS yields. */
        struct FreeBoxLoss
        {
            ValueID box = K_NO_VALUE;          /**< The sum of `(1 - CIoU) * weight`. */
            ValueID distribution = K_NO_VALUE; /**< The bins' cross entropy; absent for one bin. */
        };

        /** @brief Holds the normalised value and the two row statistics LAYER_NORM saves. */
        struct LayerNormResult
        {
            ValueID output;         /**< @brief The normalised [..., D] value. */
            ValueID saved_mean;     /**< @brief The mean of each row, [rows]. */
            ValueID saved_inv_std;  /**< @brief 1/sqrt(var + eps) of each row, [rows]. */
        };

        /** @brief Holds the three gradients LAYER_NORM_BACKWARD yields. */
        struct LayerNormGrads
        {
            ValueID dx;      /**< @brief The [..., D] input gradient. */
            ValueID dgamma;  /**< @brief The [D] gain gradient. */
            ValueID dbeta;   /**< @brief The [D] bias gradient. */
        };

        /** @brief Holds the masked value and the mask K_DROPOUT saves for its gradient. */
        struct DropoutResult
        {
            ValueID output;      /**< @brief The input times the mask, shaped like the input. */
            ValueID saved_mask;  /**< @brief The mask of the run: 0 or 1/(1 - rate) per element. */
        };

        /** @brief Names whether a vector's shape is a prefix or a suffix of the tensor's. */
        enum class BroadcastSide : std::uint8_t
        {
            /** @brief The vector's shape is a prefix: one element per outer index. */
            Leading,
            /** @brief The vector's shape is a suffix: one element per inner index. */
            Trailing,
        };

        /**
         * @brief Returns the side a broadcast or sum-along node holds in attribute flag 0.
         * @return Trailing when the flag is set, Leading otherwise.
         */
        [[nodiscard]] constexpr BroadcastSide broadcast_side(const Attributes& attributes) noexcept
        {
            return attributes.flag(0) ? BroadcastSide::Trailing : BroadcastSide::Leading;
        }

        /** @brief Names the attribute slot of a K_DROPOUT node that holds its rate. */
        inline constexpr std::size_t K_DROPOUT_RATE_SLOT = 0;

        /** @brief Returns the site seed a K_DROPOUT node holds in attribute slots 1 and 2. */
        [[nodiscard]] std::uint64_t dropout_seed(const Attributes& attributes) noexcept;

        /**
         * @class GraphBuilder
         * @brief Emits shape-checked IR nodes into a Graph.
         *
         * An emitter takes its operands as Traced and returns a Traced or a Result. Handed a
         * failed operand it returns that failure and emits nothing; a description it refuses
         * marks the graph through refuse() and returns InvalidDescription.
         */
        class GraphBuilder
        {
            public:
                /**
                 * @brief Wraps @p graph for emission.
                 * @param graph The graph to append to; must outlive this builder.
                 */
                explicit GraphBuilder(Graph& graph) noexcept : graph_(&graph)
                {

                }

                /** @brief The graph being built. */
                Graph& graph() const noexcept { return *graph_; }

                /**
                 * @brief Declares a minibatch input: a leaf rewritten every step.
                 * @param debug_name A label for diagnostics; must outlive the graph.
                 * @return The new value's id.
                 */
                ValueID input(Shape shape, std::string_view debug_name,
                              DType dtype = DType::Float32) const noexcept;

                /**
                 * @brief Declares a learnable parameter: a leaf that needs a gradient.
                 * @param debug_name A label for diagnostics; must outlive the graph.
                 * @return The new value's id.
                 */
                ValueID parameter(Shape shape, std::string_view debug_name,
                                  DType dtype = DType::Float32) const noexcept;

                /**
                 * @brief Declares a buffer leaf: persistent, no gradient, not rewritten per step.
                 * @param debug_name A label for diagnostics; must outlive the graph.
                 * @return The new value's id, with the BUFFER lifetime.
                 */
                ValueID buffer(Shape shape, std::string_view debug_name,
                               DType dtype = DType::Float32) const noexcept;

                /**
                 * @brief Emits MATMUL, C = op(A) * op(B): [m, n], or [B, m, n] for rank 3.
                 * @param a Left operand: a rank-2 matrix, or a rank-3 [B, rows, cols] batch.
                 * @param b Right operand, of the same rank and batch count as @p a.
                 * @return The product, or InvalidDescription when the ranks differ or are not 2
                 *         or 3, or the element types, inner extents or batches disagree.
                 */
                [[nodiscard]] Traced matmul(const Traced& a, const Traced& b,
                                            bool transpose_a = false,
                                            bool transpose_b = false) const noexcept;

                /**
                 * @brief Emits @c K_BIAS_ADD: Y = X + 1 * bias^T, over an [N, C] X.
                 * @param x The [N, C] matrix.
                 * @param bias The [C] row added to every row of @p x.
                 * @return The sum, or InvalidDescription when the ranks, extents or element
                 *         types do not line up.
                 */
                [[nodiscard]] Traced bias_add(const Traced& x, const Traced& bias) const noexcept;

                /**
                 * @brief Emits @c K_SUM_ROWS: the column sums of an [N, C] matrix.
                 * @return The [C] result, or InvalidDescription when @p x is not rank 2.
                 */
                [[nodiscard]] Traced sum_rows(const Traced& x) const noexcept;

                /**
                 * @brief Emits @c K_GATHER_ROWS: the rows of @p table that @p indices names.
                 * @param table A [V, D] real floating value.
                 * @param indices An INT32 or INT64 value; an index outside [0, V) gives a row of zeros.
                 * @return The [..., D] result, or InvalidDescription when an operand or an extent does not fit.
                 */
                [[nodiscard]] Traced gather_rows(const Traced& table, const Traced& indices) const noexcept;

                /**
                 * @brief Emits @c K_SCATTER_ADD_ROWS: a zero [table_rows, D] with each row of @p rows added
                 *        to the row its index names, in index order.
                 * @param indices An INT32 or INT64 value shaped like @p rows less its last axis; an index
                 *        outside [0, V) skips its row.
                 * @return The result, or InvalidDescription when an argument does not fit.
                 */
                [[nodiscard]] Traced scatter_add_rows(const Traced& rows, const Traced& indices,
                                                      int64_t table_rows) const noexcept;

                /**
                 * @brief Emits @c K_TAKE_ALONG: values[r, index[r]] for each row r.
                 * @param values An [R, C] value of a real floating type.
                 * @param index An INT32 or INT64 [R] value; an element outside [0, C) selects
                 *        nothing and its result reads as zero.
                 * @return The [R] result, or InvalidDescription when an operand does not fit.
                 */
                [[nodiscard]] Traced take_along(const Traced& values,
                                                const Traced& index) const noexcept;

                /**
                 * @brief Emits @c K_PUT_ALONG: a zeroed [R, columns] result holding picked[r] at
                 *        column index[r] of row r.
                 * @param picked An [R] real floating value.
                 * @param index An INT32 or INT64 [R] value; an index outside [0, columns) is skipped.
                 * @param columns The column count of the result, stored in attribute slot 0.
                 * @return The [R, columns] result, or InvalidDescription when an operand does not fit.
                 */
                [[nodiscard]] Traced put_along(const Traced& picked, const Traced& index,
                                               int64_t columns) const noexcept;

                /**
                 * @brief Emits @c K_ARGMAX_ROWS: the column of the largest element of each row.
                 * @param x An [R, C] value of a real floating type.
                 * @return The INT64 [R] result, the lowest column on a tie, or InvalidDescription
                 *         when @p x is not a non-empty rank-2 floating value.
                 */
                [[nodiscard]] Traced argmax_rows(const Traced& x) const noexcept;

                /**
                 * @brief Emits @c K_BROADCAST_ADD: x + vector, the vector broadcast along one side.
                 * @param vector A prefix (Leading) or suffix (Trailing) of @p x's shape, of its type.
                 * @param side Stored in attribute flag 0.
                 * @return The result, shaped and typed like @p x, or InvalidDescription when the vector
                 *         is not that prefix or suffix or the element types differ.
                 */
                [[nodiscard]] Traced broadcast_add(const Traced& x, const Traced& vector,
                                                   BroadcastSide side) const noexcept;

                /** @brief Emits @c K_BROADCAST_SUB: x - vector, as broadcast_add does. */
                [[nodiscard]] Traced broadcast_sub(const Traced& x, const Traced& vector,
                                                   BroadcastSide side) const noexcept;

                /** @brief Emits @c K_BROADCAST_MUL: x * vector, as broadcast_add does. */
                [[nodiscard]] Traced broadcast_mul(const Traced& x, const Traced& vector,
                                                   BroadcastSide side) const noexcept;

                /** @brief Emits @c K_BROADCAST_DIV: x / vector, as broadcast_add does. */
                [[nodiscard]] Traced broadcast_div(const Traced& x, const Traced& vector,
                                                   BroadcastSide side) const noexcept;

                /**
                 * @brief Emits @c K_SUM_ALONG: @p x summed down to @p kept.
                 * @param kept A prefix (Leading) or a suffix (Trailing) of @p x's shape.
                 * @param side Stored in attribute flag 0.
                 * @return The result, shaped @p kept and typed like @p x, or InvalidDescription
                 *         when @p kept is not that prefix or suffix.
                 */
                [[nodiscard]] Traced sum_along(const Traced& x, Shape kept,
                                               BroadcastSide side) const noexcept;

                /**
                 * @brief Emits @c K_FAKE_QUANTIZE: @p x rounded onto @p grid times @p scale.
                 *
                 * Its gradient passes where the grid does not clamp; @p scale takes the learned
                 * step size gradient of Esser et al. times the grid's gradient scale.
                 * @param scale [1] per tensor, else the size of the grid's axis; @p x's dtype.
                 * @return The result, shaped and typed like @p x, or InvalidDescription.
                 */
                [[nodiscard]] Traced fake_quantize(const Traced& x, const Traced& scale,
                                                   const FakeQuantGrid& grid) const noexcept;

                /** @brief Emits @c K_FAKE_QUANTIZE_MASK, one where @p grid does not clamp. */
                [[nodiscard]] Traced fake_quantize_mask(const Traced& x, const Traced& scale,
                                                        const FakeQuantGrid& grid) const noexcept;

                /** @brief Emits @c K_FAKE_QUANTIZE_STEP, each entry's step size gradient. */
                [[nodiscard]] Traced fake_quantize_step(const Traced& x, const Traced& scale,
                                                        const FakeQuantGrid& grid) const noexcept;

                /**
                 * @brief Emits @c K_CAUSAL_MASK: @p scores with every entry above the diagonal of
                 *        its last two axes replaced by @p fill.
                 * @param scores A [..., T, T] value of a real floating type.
                 * @param fill The replacement, stored in attribute slot 0; must be finite.
                 * @return The result, or InvalidDescription when an argument does not fit.
                 */
                [[nodiscard]] Traced causal_mask(const Traced& scores, double fill) const noexcept;

                /** @brief Emits @c K_ADD; InvalidDescription for unequal shapes or types. */
                [[nodiscard]] Traced add(const Traced& a, const Traced& b) const noexcept;

                /** @brief Emits @c K_SUB; InvalidDescription for unequal shapes or types. */
                [[nodiscard]] Traced sub(const Traced& a, const Traced& b) const noexcept;

                /** @brief Emits @c K_MUL; InvalidDescription for unequal shapes or types. */
                [[nodiscard]] Traced mul(const Traced& a, const Traced& b) const noexcept;

                /** @brief Emits DIV: a / b; InvalidDescription for unequal shapes or types. */
                [[nodiscard]] Traced div(const Traced& a, const Traced& b) const noexcept;

                /** @brief Emits MINIMUM; InvalidDescription for unequal shapes or types. */
                [[nodiscard]] Traced minimum(const Traced& a, const Traced& b) const noexcept;

                /** @brief Emits MAXIMUM; InvalidDescription for unequal shapes or types. */
                [[nodiscard]] Traced maximum(const Traced& a, const Traced& b) const noexcept;

                /**
                 * @brief Emits LESS_EQUAL: 1 where a <= b and 0 elsewhere.
                 * @return The mask, in the shape, dtype and layout of @p a, or
                 *         InvalidDescription for unequal shapes or types.
                 */
                [[nodiscard]] Traced less_equal(const Traced& a, const Traced& b) const noexcept;

                /**
                 * @brief Emits SELECT: a where the condition is non-zero, b elsewhere.
                 * @param condition A mask holding 0 or 1, in the shape and dtype of @p a.
                 * @return The selection, or InvalidDescription when the three operands differ
                 *         in shape or type.
                 */
                [[nodiscard]] Traced select(const Traced& condition, const Traced& a,
                                            const Traced& b) const noexcept;

                /** @brief Emits @c K_SCALE: Y = alpha * X. */
                [[nodiscard]] Traced scale(const Traced& x, double alpha) const noexcept;

                /**
                 * @brief Emits DYNAMIC_SCALE: Y = X * S[0] with S in device memory.
                 * @param factor A 1-element value of the element type of @p x.
                 * @return The scaled value, or InvalidDescription when @p factor is not one
                 *         element of that type.
                 */
                [[nodiscard]] Traced dynamic_scale(const Traced& x, const Traced& factor,
                                                   std::string_view debug_name =
                                                       "dynamic_scale") const noexcept;

                /** @brief Emits @c K_EXP: elementwise exp(X), out of place. */
                [[nodiscard]] Traced exp(const Traced& x) const noexcept;

                /**
                 * @brief Emits @c K_SQRT: elementwise square root, out of place.
                 * @note An element below zero gives what the kernel gives; no check is added.
                 */
                [[nodiscard]] Traced sqrt(const Traced& x) const noexcept;

                /**
                 * @brief Emits @c K_LOG: elementwise natural logarithm, out of place.
                 * @note An element at or below zero gives what the kernel gives; no check is added.
                 */
                [[nodiscard]] Traced log(const Traced& x) const noexcept;

                /**
                 * @brief Emits @c K_POW: elementwise x raised to @p exponent, out of place.
                 * @param exponent Stored in attribute slot 0; must be finite. A reciprocal root
                 *        is pow(x, -0.5).
                 * @return The result, or InvalidDescription for an exponent that is not finite.
                 * @note An element outside the power's domain gives what the kernel gives.
                 */
                [[nodiscard]] Traced pow(const Traced& x, double exponent) const noexcept;

                /** @brief Emits ABS: elementwise |x|, out of place. */
                [[nodiscard]] Traced abs(const Traced& x) const noexcept;

                /** @brief Emits ATAN: elementwise arctangent of x, out of place. */
                [[nodiscard]] Traced atan(const Traced& x) const noexcept;

                /** @brief Emits SOFTPLUS: elementwise log(1 + exp(x)), out of place. */
                [[nodiscard]] Traced softplus(const Traced& x) const noexcept;

                /**
                 * @brief Emits ZERO: a fresh all-zero tensor with no operands.
                 * @return The new value id.
                 */
                ValueID zeros(Shape shape, DType dtype = DType::Float32) const noexcept;

                /**
                 * @brief Emits ZERO adopting the layout of @p like.
                 * @param like Value whose layout the zeros adopt.
                 * @return The new value, or the failure @p like holds.
                 */
                [[nodiscard]] Traced zeros_like(const Traced& like, Shape shape,
                                                DType dtype = DType::Float32) const noexcept;

                /**
                 * @brief Emits CONSTANT: a tensor with no operands, filled with @p value.
                 * @param value The fill, stored in attribute slot 0.
                 * @return The new value in the NHWC layout, requiring no gradient, or
                 *         InvalidDescription when @p dtype is not half, float32 or float64.
                 */
                [[nodiscard]] Traced constant(Shape shape, double value,
                                              DType dtype = DType::Float32) const noexcept;

                /**
                 * @brief Emits CONSTANT in the shape, element type and layout of @p x.
                 * @param x The value described; it is not read.
                 * @return The new value, or InvalidDescription when @p x is not real floating.
                 */
                [[nodiscard]] Traced constant_like(const Traced& x, double value) const noexcept;

                /** @brief Emits @c K_RELU. */
                [[nodiscard]] Traced relu(const Traced& x) const noexcept;

                /** @brief Emits @c K_GELU (tanh approximation). */
                [[nodiscard]] Traced gelu(const Traced& x) const noexcept;

                /** @brief Emits @c K_SIGMOID. */
                [[nodiscard]] Traced sigmoid(const Traced& x) const noexcept;

                /** @brief Emits @c K_TANH. */
                [[nodiscard]] Traced tanh(const Traced& x) const noexcept;

                /** @brief Emits SILU: elementwise x * sigmoid(x). */
                [[nodiscard]] Traced silu(const Traced& x) const noexcept;

                /** @brief Emits MISH: elementwise x * tanh(log(1 + exp(x))). */
                [[nodiscard]] Traced mish(const Traced& x) const noexcept;

                /**
                 * @brief Emits LEAKY_RELU with the given negative slope.
                 * @param slope The negative-side slope; must lie in (0, 1).
                 * @return The activated value, or InvalidDescription for a slope outside (0, 1).
                 */
                [[nodiscard]] Traced leaky_relu(const Traced& x, double slope) const noexcept;

                /**
                 * @brief Emits an activation gradient operation.
                 * @param op An activation backward OpID; any other is fatal.
                 * @param primal The forward input or forward output tensor.
                 * @param attributes Optional attributes such as leaky ReLU slope.
                 * @return The gradient, or InvalidDescription for an illegal slope or operands
                 *         of unequal shape or type.
                 */
                [[nodiscard]] Traced activation_backward(OpID op, const Traced& dy,
                                                         const Traced& primal,
                                                         const Attributes& attributes = {}) const noexcept;

                /**
                 * @brief Emits @c K_LOG_SOFTMAX over the rows of an [N, C] matrix.
                 * @return The [N, C] log-probabilities, or InvalidDescription when @p x is not
                 *         rank 2.
                 */
                [[nodiscard]] Traced log_softmax(const Traced& x) const noexcept;

                /**
                 * @brief Emits a softmax over the last axis: RESHAPE, LOG_SOFTMAX, EXP, RESHAPE.
                 * @return The probabilities, with the shape of @p x, or InvalidDescription when
                 *         @p x has rank below two.
                 */
                [[nodiscard]] Traced softmax(const Traced& x) const noexcept;

                /**
                 * @brief Emits @c K_LOG_SOFTMAX_BACKWARD: dy - exp(log_probs) * rowsum(dy).
                 * @param log_probs The [N, C] result of the @c K_LOG_SOFTMAX being differentiated.
                 * @return The [N, C] gradient of the logits, or InvalidDescription when the two
                 *         operands are not rank 2 of one shape and one real floating type.
                 */
                [[nodiscard]] Traced log_softmax_backward(const Traced& dy,
                                                          const Traced& log_probs) const noexcept;

                /**
                 * @brief Emits @c K_NLL_LOSS: the mean negative log-likelihood.
                 * @param log_probs An [N, C] value, normally a @c K_LOG_SOFTMAX result.
                 * @param one_hot An [N, C] one-hot target matrix.
                 * @return A 1-element loss, or InvalidDescription when the operands are not
                 *         rank 2 of one shape and one type.
                 */
                [[nodiscard]] Traced nll_loss(const Traced& log_probs,
                                              const Traced& one_hot) const noexcept;

                /**
                 * @brief Emits @c K_LOGISTIC_LOSS: the sum of `(softplus(x) - x * t) * w`.
                 * @param weights Shaped as the logits; absent for a weight of 1.
                 * @return A 1-element loss, or InvalidDescription when the operands are not of
                 *         one shape and one real floating type.
                 */
                [[nodiscard]] Traced logistic_loss(const Traced& logits, const Traced& targets,
                                                   const Traced& weights = {}) const noexcept;

                /**
                 * @brief Emits @c K_LOGISTIC_LOSS_BACKWARD, the gradient by the logits.
                 * @param dloss The 1-element gradient of the loss.
                 * @return A value like @p logits, or InvalidDescription as logistic_loss().
                 */
                [[nodiscard]] Traced logistic_loss_backward(
                    const Traced& dloss, const Traced& logits, const Traced& targets,
                    const Traced& weights = {}) const noexcept;

                /**
                 * @brief Emits @c K_FREE_BOX_LOSS over one level of an anchor-free head.
                 * @return Its sums, or InvalidDescription when a value of @p values has another
                 *         shape or type than FreeBoxValues states.
                 */
                [[nodiscard]] Result<FreeBoxLoss> free_box_loss(
                    const FreeBoxValues& values) const noexcept;

                /**
                 * @brief Emits @c K_FREE_BOX_LOSS_BACKWARD, the gradient by the boxes.
                 * @param dbox The 1-element gradient of the box sum.
                 * @param ddistribution The gradient of the other; absent as bin_weights is.
                 * @return A value like the boxes, or InvalidDescription as free_box_loss().
                 */
                [[nodiscard]] Traced free_box_loss_backward(
                    const FreeBoxValues& values, const Traced& dbox,
                    const Traced& ddistribution = {}) const noexcept;

                /**
                 * @brief Emits @c K_FREE_BOX_DECODE over one level of an anchor-free head.
                 * @param sides A float32 `[B, H, W, 4 * bins]` value of logits, or of distances
                 *        in cells for one bin: left, top, right, bottom.
                 * @param stride The pixels of a cell, above 0.
                 * @return `[B * H * W, 4]` centre x, centre y, width and height in pixels, or
                 *         InvalidDescription when an operand does not fit.
                 */
                [[nodiscard]] Traced free_box_decode(const Traced& sides,
                                                     double stride) const noexcept;

                /**
                 * @brief Emits @c K_ANCHOR_DECODE over one anchor slot of a head.
                 * @param head A float32 `[B, H, W, A * (5 + classes)]` value.
                 * @return One row per cell, or InvalidDescription when the head does not hold
                 *         the slot, or a stride, an anchor side or the scale is not above 0.
                 */
                [[nodiscard]] Result<AnchorDetections> anchor_decode(
                    const Traced& head, std::int64_t classes,
                    const AnchorSlot& slot) const noexcept;

                /**
                 * @brief Emits @c K_TOP_ROWS: where the largest values of each row are.
                 * @param values A float32 [R, C] value; a NaN ranks above every number.
                 * @param kept The positions per row, in [1, C].
                 * @return INT64 [R, kept] positions `r * C + c`, ascending within a row, the
                 *         lowest ones of a tie, or InvalidDescription when an operand does not fit.
                 */
                [[nodiscard]] Traced top_rows(const Traced& values,
                                              std::int64_t kept) const noexcept;

                /**
                 * @brief Emits ACCUMULATE: acc_out = acc + delta into buffer of @p acc.
                 * @return The accumulated value, or InvalidDescription when the operands differ
                 *         in shape or type.
                 */
                [[nodiscard]] Traced accumulate(const Traced& acc, const Traced& delta) const noexcept;

                /**
                 * @brief Emits LAYOUT_CONVERT to permute between NHWC and NCHW layouts.
                 * @return The converted value, or InvalidDescription when @p x is not rank 4.
                 */
                [[nodiscard]] Traced layout_convert(const Traced& x, TensorLayout layout) const noexcept;

                /**
                 * @brief Emits CAST: a copy of @p x converted to @p dtype.
                 * @return The converted value, or InvalidDescription when either element type is
                 *         not a real float.
                 */
                [[nodiscard]] Traced cast(const Traced& x, DType dtype,
                                          std::string_view debug_name = "cast") const noexcept;

                /**
                 * @brief Emits CAST writing directly into an existing value buffer.
                 * @param destination The value to write; must have no producer yet.
                 * @return Success, or InvalidDescription when the shapes differ or an element
                 *         type is not a real float.
                 */
                [[nodiscard]] Status cast_into(const Traced& source, ValueID destination) const noexcept;

                /**
                 * @brief Declares a value with the same shape, dtype and lifetime as @p like.
                 * @param debug_name A label for diagnostics; must outlive the graph.
                 * @return The new value's id.
                 */
                ValueID like(ValueID like, std::string_view debug_name = {}) const noexcept;

                /**
                 * @brief Declares a value inheriting the layout of @p like.
                 * @return The new value id.
                 */
                ValueID declare_like(ValueID like, Shape shape, DType dtype,
                                     Lifetime lifetime, std::string_view debug_name) const noexcept;

                /**
                 * @brief Emits IM2COL: expands convolution windows into matrix rows.
                 * @param x The [N,H,W,C] input tensor.
                 * @return The column matrix, or InvalidDescription when @p x is not rank 4
                 *         NHWC or the window does not fit.
                 */
                [[nodiscard]] Traced im2col(const Traced& x, const ConvGeometry& g) const noexcept;

                /**
                 * @brief Emits IM2COL with explicit output extents.
                 * @param out_h Number of window rows; @p out_w Number of window columns.
                 * @return The column matrix, or InvalidDescription.
                 */
                [[nodiscard]] Traced im2col_with_extents(const Traced& x, const ConvGeometry& g,
                                                         int64_t out_h, int64_t out_w) const noexcept;

                /**
                 * @brief Emits COL2IM: the adjoint operation of IM2COL.
                 * @param image_shape The [N,H,W,C] image shape to reconstruct.
                 * @return The image, or InvalidDescription when shapes, ranks or implied
                 *         extents disagree.
                 */
                [[nodiscard]] Traced col2im(const Traced& cols, Shape image_shape,
                                            const ConvGeometry& g) const noexcept;

                /**
                 * @brief Emits COL2IM with explicit window counts.
                 * @param out_h Window rows; @p out_w Window columns.
                 * @return The reconstructed image, or InvalidDescription.
                 */
                [[nodiscard]] Traced col2im_with_extents(const Traced& cols, Shape image_shape,
                                                         const ConvGeometry& g,
                                                         int64_t out_h, int64_t out_w) const noexcept;

                /**
                 * @brief Emits a convolution as IM2COL and MATMUL, with symmetric padding assumed.
                 * @param weight The [C_out,kernel_h,kernel_w,C_in] filters, matching @p g and @p x.
                 * @param bias The [C_out] bias, or an absent Traced to add none.
                 * @return The [N,out_h,out_w,C_out] value, or InvalidDescription.
                 */
                [[nodiscard]] Traced conv2d(const Traced& x, const Traced& weight,
                                            const Traced& bias, const ConvGeometry& g) const noexcept;

                /**
                 * @brief Emits a convolution as IM2COL and MATMUL with explicit output extents.
                 * @param out_h The output rows, which a trailing pad may make differ from the
                 *        symmetric rule.
                 * @param out_w The output columns.
                 * @return The [N,out_h,out_w,C_out] value, or InvalidDescription.
                 */
                [[nodiscard]] Traced conv2d_with_extents(const Traced& x, const Traced& weight,
                                                         const Traced& bias, const ConvGeometry& g,
                                                         int64_t out_h,
                                                         int64_t out_w) const noexcept;

                /**
                 * @brief Emits K_DEPTHWISE_CONV2D: each channel filtered by its own taps.
                 * @param weight The [kernel_h,kernel_w,C] taps, of the input's element type.
                 * @return The [N,out_h,out_w,C] value, or InvalidDescription when @p x, the
                 *         taps or the window disagree with @p g.
                 */
                [[nodiscard]] Traced depthwise_conv2d(const Traced& x, const Traced& weight,
                                                      const ConvGeometry& g) const noexcept;

                /**
                 * @brief Emits K_DEPTHWISE_CONV2D_BACKWARD_INPUT: the gradient of the input.
                 * @param input_shape The [N,H,W,C] shape of the forward input.
                 * @return The input gradient, or InvalidDescription when the shapes disagree.
                 */
                [[nodiscard]] Traced depthwise_conv2d_backward_input(const Traced& dy,
                                                                     const Traced& weight,
                                                                     Shape input_shape,
                                                                     const ConvGeometry& g) const noexcept;

                /**
                 * @brief Emits K_DEPTHWISE_CONV2D_BACKWARD_WEIGHT: the gradient of the taps.
                 * @return The tap gradient, or InvalidDescription when the shapes disagree.
                 */
                [[nodiscard]] Traced depthwise_conv2d_backward_weight(const Traced& dy,
                                                                      const Traced& x,
                                                                      const ConvGeometry& g) const noexcept;

                /**
                 * @brief Emits @c K_MAXPOOL2D, with symmetric padding assumed.
                 * @return The pooled value and its argmax indices, or InvalidDescription when
                 *         @p x is not rank 4 NHWC or the window does not fit.
                 */
                [[nodiscard]] Result<PoolResult> maxpool2d(const Traced& x,
                                                           const ConvGeometry& g) const noexcept;

                /**
                 * @brief Emits MAXPOOL2D with explicit output extents.
                 * @return The pooled value and argmax indices, or InvalidDescription.
                 */
                [[nodiscard]] Result<PoolResult> maxpool2d_with_extents(const Traced& x,
                                                                        const ConvGeometry& g,
                                                                        int64_t out_h,
                                                                        int64_t out_w) const noexcept;

                /**
                 * @brief Emits @c K_AVGPOOL2D. Divides by the full window area.
                 * @return The pooled value, or InvalidDescription when @p x is not rank 4
                 *         NHWC or the window does not fit.
                 */
                [[nodiscard]] Traced avgpool2d(const Traced& x, const ConvGeometry& g) const noexcept;

                /**
                 * @brief Emits @c K_AVGPOOL2D with explicit output extents.
                 * @return The pooled value, or InvalidDescription.
                 */
                [[nodiscard]] Traced avgpool2d_with_extents(const Traced& x, const ConvGeometry& g,
                                                            int64_t out_h,
                                                            int64_t out_w) const noexcept;

                /**
                 * @brief Emits UPSAMPLE2D using nearest-neighbour integer scaling.
                 * @return The upsampled value, or InvalidDescription when @p x is not rank 4
                 *         NHWC or a scale is below 1.
                 */
                [[nodiscard]] Traced upsample2d(const Traced& x, int64_t scale_h,
                                                int64_t scale_w) const noexcept;

                /**
                 * @brief Emits @c K_UPSAMPLE2D_BILINEAR: each output pixel interpolated from the
                 *        four input pixels around its half-pixel centre.
                 * @return The upsampled value, or InvalidDescription when @p x is not rank 4
                 *         NHWC or a scale is below 1.
                 */
                [[nodiscard]] Traced upsample2d_bilinear(const Traced& x, int64_t scale_h,
                                                         int64_t scale_w) const noexcept;

                /**
                 * @brief Emits @c K_SPATIAL_MEAN: the mean of every [H,W] plane.
                 * @return The @c [N,C] result, or InvalidDescription when @p x is not rank 4
                 *         NHWC.
                 */
                [[nodiscard]] Traced spatial_mean(const Traced& x) const noexcept;

                /**
                 * @brief Emits MAXPOOL2D_BACKWARD routing gradients through argmax indices.
                 * @param input_shape The [N,H,W,C] shape of the pooled input.
                 * @return The input gradient, or InvalidDescription.
                 */
                [[nodiscard]] Traced maxpool2d_backward(const Traced& dy, const Traced& indices,
                                                        Shape input_shape,
                                                        const ConvGeometry& g) const noexcept;

                /**
                 * @brief Emits @c K_AVGPOOL2D_BACKWARD: spreads each gradient over its window.
                 * @return The @c [N,H,W,C] input gradient, or InvalidDescription.
                 */
                [[nodiscard]] Traced avgpool2d_backward(const Traced& dy, Shape input_shape,
                                                        const ConvGeometry& g) const noexcept;

                /**
                 * @brief Emits UPSAMPLE2D_BACKWARD summing replicas into source pixels.
                 * @return The input gradient, or InvalidDescription.
                 */
                [[nodiscard]] Traced upsample2d_backward(const Traced& dy, Shape input_shape,
                                                         int64_t scale_h, int64_t scale_w) const noexcept;

                /**
                 * @brief Emits @c K_UPSAMPLE2D_BILINEAR_BACKWARD: each input pixel gathers the
                 *        output gradients it contributed to, each by its forward weight.
                 * @return The input gradient, or InvalidDescription.
                 */
                [[nodiscard]] Traced upsample2d_bilinear_backward(const Traced& dy,
                                                                  Shape input_shape,
                                                                  int64_t scale_h,
                                                                  int64_t scale_w) const noexcept;

                /**
                 * @brief Emits SPATIAL_MEAN_BACKWARD broadcasting by 1/(H*W).
                 * @return The [N,H,W,C] input gradient, or InvalidDescription when @p dy is not
                 *         rank 2 or @p input_shape is not rank 4.
                 */
                [[nodiscard]] Traced spatial_mean_backward(const Traced& dy,
                                                           Shape input_shape) const noexcept;

                /**
                 * @brief Emits @c K_CONCAT_CHANNELS: joins operands along the channel axis.
                 * @param parts The @c [N,H,W,C_i] operands sharing N, H, W and dtype.
                 * @return The @c [N,H,W,sum(C_i)] result, or InvalidDescription when @p parts
                 *         is empty or an operand misfits.
                 */
                [[nodiscard]] Traced concat_channels(
                    SushiRuntime::span<const ValueID> parts) const noexcept;

                /**
                 * @brief Emits SLICE_CHANNELS extracting a contiguous channel slice.
                 * @return The [N,H,W,count] slice, or InvalidDescription when the range exceeds
                 *         the channels or @p x is not rank 4 NHWC.
                 */
                [[nodiscard]] Traced slice_channels(const Traced& x, int64_t offset,
                                                    int64_t count) const noexcept;

                /**
                 * @brief Emits CHANNEL_AFFINE: per-channel Y = gamma * X + beta.
                 * @return The [N,H,W,C] result, or InvalidDescription.
                 */
                [[nodiscard]] Traced channel_affine(const Traced& x, const Traced& gamma,
                                                    const Traced& beta) const noexcept;

                /**
                 * @brief Sums an [N,H,W,C] tensor down to [C] per-channel sums.
                 * @return The [C] sums, or InvalidDescription when @p x is not rank 4 NHWC.
                 */
                [[nodiscard]] Traced sum_channels(const Traced& x) const noexcept;

                /**
                 * @brief Emits BATCHNORM2D normalising across N, H, and W dimensions.
                 * @param epsilon Small constant added to variance; must be positive.
                 * @return The normalised value, the saved statistics and the batch variance, or
                 *         InvalidDescription.
                 */
                [[nodiscard]] Result<BatchNormResult> batchnorm2d(const Traced& x,
                                                                  const Traced& gamma,
                                                                  const Traced& beta,
                                                                  double epsilon) const noexcept;

                /**
                 * @brief Emits BATCHNORM2D_BACKWARD producing dx, dgamma, and dbeta.
                 * @return The input, scale, and shift gradients, or InvalidDescription.
                 */
                [[nodiscard]] Result<BatchNormGrads> batchnorm2d_backward(
                    const Traced& dy, const Traced& x, const Traced& gamma,
                    const Traced& saved_mean, const Traced& saved_inv_std) const noexcept;

                /**
                 * @brief Emits BATCHNORM_FOLD: the scale and shift of fixed statistics.
                 * @param epsilon Constant added to the variance; must be positive.
                 * @return scale = gamma / sqrt(variance + epsilon) and shift = beta - mean * scale,
                 *         or InvalidDescription when the four operands do not share one [C]
                 *         shape, one real floating type and a layout.
                 */
                [[nodiscard]] Result<BatchNormFold> batchnorm_fold(const Traced& gamma,
                                                                   const Traced& beta,
                                                                   const Traced& mean,
                                                                   const Traced& variance,
                                                                   double epsilon) const noexcept;

                /**
                 * @brief Emits @c K_LAYER_NORM: each [D] row of @p x minus its mean, over the
                 *        root of its biased variance plus @p epsilon, times gamma, plus beta.
                 * @param x A [..., D] value of a real floating type, of rank one or more.
                 * @param epsilon Added to each row's variance; must be positive.
                 * @return The result and the saved statistics, or InvalidDescription.
                 */
                [[nodiscard]] Result<LayerNormResult> layer_norm(const Traced& x,
                                                                 const Traced& gamma,
                                                                 const Traced& beta,
                                                                 double epsilon) const noexcept;

                /**
                 * @brief Emits @c K_LAYER_NORM_BACKWARD: the gradients of x, gamma and beta.
                 * @param saved_mean The [rows] means and @p saved_inv_std the [rows] inverse
                 *        deviations the forward saved.
                 * @return The three gradients, or InvalidDescription when an operand misfits.
                 */
                [[nodiscard]] Result<LayerNormGrads> layer_norm_backward(
                    const Traced& dy, const Traced& x, const Traced& gamma,
                    const Traced& saved_mean, const Traced& saved_inv_std) const noexcept;

                /**
                 * @brief Emits @c K_DROPOUT: @p x times a mask whose elements are 0 with
                 *        probability @p rate and 1/(1 - rate) otherwise, drawn at each replay.
                 * @param rate Stored in attribute slot 0; must lie in (0, 1).
                 * @param seed The site seed, stored in slots 1 and 2; dropout_seed() reads it.
                 * @return The result and the saved mask, or InvalidDescription.
                 */
                [[nodiscard]] Result<DropoutResult> dropout(const Traced& x, double rate,
                                                            std::uint64_t seed) const noexcept;

                /**
                 * @brief Emits @c K_RESHAPE: a view of @p x with different extents.
                 * @return The reshaped value, or InvalidDescription when @p shape's element
                 *         count differs from @p x's.
                 */
                [[nodiscard]] Traced reshape(const Traced& x, Shape shape) const noexcept;

                /**
                 * @brief Emits @c K_TRANSPOSE: @p x copied with its non-batch axes permuted.
                 * @param x A real floating value with a batch axis and at least one more.
                 * @param permutation Entry k names the per-sample axis of @p x that becomes axis k of the
                 *        result; stored in attribute slots 0 to 4. The batch axis stays first.
                 * @return The permuted value, or InvalidDescription when @p permutation is no permutation
                 *         of the per-sample axes or needs more than four runs (see plan_permuted_copy).
                 */
                [[nodiscard]] Traced transpose(
                    const Traced& x, SushiRuntime::span<const int64_t> permutation) const noexcept;

                /**
                 * @brief Emits STOP_GRADIENT: the value of @p x, with no gradient path back to it.
                 * @return A value shaped, typed and laid out like @p x that requires no gradient.
                 */
                [[nodiscard]] Traced stop_gradient(const Traced& x) const noexcept;

                /**
                 * @brief Records on the graph that a description was refused.
                 * @param failure The refusal an emitter built; see SA_REFUSE_IF.
                 * @return @p failure, for the emitter to return.
                 */
                [[nodiscard]] Status refuse(Status failure) const noexcept
                {
                    graph_->mark_refused();
                    return failure;
                }

                /**
                 * @brief Records on the graph a failure that a call made while tracing returned.
                 * @return @p outcome unchanged; a success leaves the graph as it is.
                 */
                [[nodiscard]] Status observe(Status outcome) const noexcept
                {
                    if (!outcome.is_ok())
                        graph_->mark_refused();

                    return outcome;
                }

                /**
                 * @brief Records on the graph a failure that a call made while tracing returned.
                 * @return @p outcome unchanged; a held value leaves the graph as it is.
                 */
                template<typename T>
                [[nodiscard]] Result<T> observe(Result<T> outcome) const noexcept
                {
                    if (!outcome.has_value())
                        graph_->mark_refused();

                    return outcome;
                }

            private:
                /** @brief Appends a value with no producer to the graph. */
                ValueID declare(Shape shape, DType dtype, Lifetime lifetime,
                                std::string_view debug_name = {}) const;

                /** @brief Emits a binary node over two operands of one shape and type. */
                Traced elementwise(OpID op, const Traced& a, const Traced& b,
                                   std::string_view what) const;

                /** @brief Emits a unary node shaped, typed and laid out like its operand. */
                Traced unary(OpID op, const Traced& x) const;

                /**
                 * @brief Emits a broadcast node: @p x against a vector at @p side of its shape.
                 * @param what The emitter's name, as a refusal message spells it.
                 */
                Traced broadcast(OpID op, const Traced& x, const Traced& vector, BroadcastSide side,
                                 std::string_view what) const;

                /** @brief Declares a fake quantisation node of @p op after checking operands. */
                Traced quantization(OpID op, const Traced& x, const Traced& scale,
                                    const FakeQuantGrid& grid, std::string_view what) const;

                /**
                 * @brief Returns InvalidDescription, without marking the graph, when @p a and
                 *        @p b differ in shape or element type.
                 */
                Status require_same(ValueID a, ValueID b, std::string_view what) const;

                /** @brief Refuses what LOGISTIC_LOSS does not read; @p weights may be absent. */
                Status require_logistic_operands(ValueID logits, ValueID targets,
                                                 ValueID weights) const;

                /** @brief Refuses a @p gradient that is not one element of @p dtype. */
                Status require_loss_gradient(ValueID gradient, DType dtype,
                                             std::string_view what) const;

                /** @brief Refuses values whose shape or type FreeBoxValues does not state. */
                Status require_box_values(const FreeBoxValues& values) const;

                /** @brief Points at the graph this builder appends to. */
                Graph* graph_;
        };

    } // namespace Graph
} // namespace SushiAI

/**
 * @brief Returns a refusal through @p builder with a formatted message when @p condition holds.
 * @param builder An object whose @c refuse(Status) records the refusal and returns the Status.
 * @param condition Expression to evaluate; the failure path runs when it is true.
 * @param ... Format string and arguments for SushiLog's format_text, evaluated only on failure.
 */
#define SA_REFUSE_IF(builder, condition, ...)                                          \
    do                                                                                 \
    {                                                                                  \
        if (condition)                                                                 \
        {                                                                              \
            return (builder).refuse(::SushiAI::Status::from_message(                   \
                ::SushiAI::StatusCode::InvalidDescription, [&]()                       \
                {                                                                      \
                    return ::SushiLog::format_text(__VA_ARGS__);                     \
                }));                                                                   \
        }                                                                              \
    } while (0)
