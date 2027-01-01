/**************************************************************************/
/* builder.cpp                                                            */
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
 * @file builder.cpp
 * @brief Implements GraphBuilder construction methods for SushiAI IR nodes.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/builder.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/graph/permuted_copy.hpp>

namespace SushiAI
{
    namespace Graph
    {
        namespace
        {
            /** @brief Counts the entries of an anchor slot ahead of its classes. */
            constexpr std::int64_t K_ANCHOR_ENTRIES = 5;

            /** @brief Names the attribute slot of the high 32 bits of a dropout site seed. */
            constexpr std::size_t K_DROPOUT_SEED_HIGH_SLOT = 1;

            /** @brief Names the attribute slot of the low 32 bits of a dropout site seed. */
            constexpr std::size_t K_DROPOUT_SEED_LOW_SLOT = 2;

            /** @brief Holds the width in bits of each half of a dropout site seed. */
            constexpr int K_SEED_HALF_BITS = 32;

            /** @brief Selects the low half of a dropout site seed. */
            constexpr std::uint64_t K_SEED_HALF_MASK = 0xFFFFFFFFull;

            /** @brief Builds a rank-1 or rank-2 Shape from loose extents. */
            Shape shape_of(int64_t rows) { return Shape{rows}; }
            Shape shape_of(int64_t rows, int64_t cols) { return Shape{rows, cols}; }
            Shape shape_of(int64_t batch, int64_t rows, int64_t cols)
            {
                return Shape{batch, rows, cols};
            }

            /**
             * @brief Returns @p leading with @p extent appended as its last axis.
             * @pre @p leading has a rank below K_MAX_RANK.
             */
            Shape with_last_axis(const Shape& leading, int64_t extent)
            {
                std::array<int64_t, K_MAX_RANK> dims{};
                const std::size_t rank = static_cast<std::size_t>(leading.rank());
                for (std::size_t axis = 0; axis < rank; ++axis)
                    dims[axis] = leading[static_cast<int32_t>(axis)];

                dims[rank] = extent;
                return Shape(SushiRuntime::span<const int64_t>(dims.data(), rank + 1));
            }

            /** @brief Reports whether @p dtype is one a row or column index may have. */
            bool is_index_dtype(DType dtype) noexcept
            {
                return dtype == DType::Int32 || dtype == DType::Int64;
            }

            /**
             * @brief Reports whether @p part is a prefix or a suffix of @p whole, by @p side.
             * @return True when @p part has at least one axis, no more than @p whole, and its
             *         extents equal the first or the last ones of @p whole.
             */
            bool is_side_of(const Shape& whole, const Shape& part, BroadcastSide side) noexcept
            {
                const int32_t part_rank = part.rank();
                const int32_t whole_rank = whole.rank();
                if (part_rank < 1 || part_rank > whole_rank)
                    return false;

                const int32_t first = side == BroadcastSide::Leading ? 0 : whole_rank - part_rank;
                for (int32_t axis = 0; axis < part_rank; ++axis)
                {
                    if (part[axis] != whole[first + axis])
                        return false;
                }

                return true;
            }

            /** @brief Returns the name of @p side as a refusal message spells it. */
            std::string_view side_name(BroadcastSide side) noexcept
            {
                return side == BroadcastSide::Leading ? "a prefix" : "a suffix";
            }

            /** @brief Returns the attributes of a node that holds @p side in flag 0. */
            Attributes side_attributes(BroadcastSide side) noexcept
            {
                Attributes attributes{};
                attributes.values[0] = side == BroadcastSide::Trailing ? 1.0 : 0.0;
                return attributes;
            }

            /** @brief Returns InvalidDescription unless @p value is tagged NHWC. */
            Status require_nhwc(const Value& value, std::string_view what)
            {
                SA_FAIL_IF(value.layout != TensorLayout::NHWC, StatusCode::InvalidDescription,
                           "{} reads NHWC; this value is NCHW. Cross with "
                           "layout_convert first (CV-3).",
                           what);
                return Status();
            }

            /** @brief Returns InvalidDescription unless both upsampling scales are at least one. */
            Status require_upsample_scales(std::string_view what, int64_t scale_h, int64_t scale_w)
            {
                SA_FAIL_IF(scale_h < 1 || scale_w < 1, StatusCode::InvalidDescription,
                           "{} needs scales of at least one; got {}x{}",
                           what, scale_h, scale_w);
                return Status();
            }
        } // namespace

        Result<SpatialExtents> window_extents(int64_t height, int64_t width, const ConvGeometry& g) noexcept
        {
            SA_FAIL_IF(g.kernel_h <= 0 || g.kernel_w <= 0, StatusCode::InvalidDescription,
                       "A window needs a positive kernel; got kernel {}x{}",
                       g.kernel_h, g.kernel_w);
            SA_FAIL_IF(g.stride_h <= 0 || g.stride_w <= 0, StatusCode::InvalidDescription,
                       "A window needs a positive stride; got stride {},{}",
                       g.stride_h, g.stride_w);
            SA_FAIL_IF(g.dilation_h <= 0 || g.dilation_w <= 0, StatusCode::InvalidDescription,
                       "A window needs a positive dilation; got dilation {},{}",
                       g.dilation_h, g.dilation_w);
            SA_FAIL_IF(g.pad_top < 0 || g.pad_left < 0, StatusCode::InvalidDescription,
                       "A window needs a non-negative padding; got padding {},{}",
                       g.pad_top, g.pad_left);

            const SpatialExtents extents{
                output_extent(height, g.pad_top, g.pad_top, g.dilation_h, g.kernel_h, g.stride_h),
                output_extent(width, g.pad_left, g.pad_left, g.dilation_w, g.kernel_w, g.stride_w)};

            SA_FAIL_IF(extents.height <= 0 || extents.width <= 0, StatusCode::InvalidDescription,
                       "A window needs to fit its padded input; got a {}x{} window dilated by "
                       "{}x{} over a {}x{} input padded by {},{}",
                       g.kernel_h, g.kernel_w, g.dilation_h, g.dilation_w, height, width,
                       g.pad_top, g.pad_left);

            return extents;
        }

        Result<SpatialExtents> upsampled_extents(int64_t height, int64_t width,
                                                 int64_t scale_h, int64_t scale_w) noexcept
        {
            SA_TRY(require_upsample_scales("upsample2d", scale_h, scale_w));

            constexpr int64_t K_LARGEST_EXTENT = std::numeric_limits<int64_t>::max();
            SA_FAIL_IF(height > K_LARGEST_EXTENT / scale_h || width > K_LARGEST_EXTENT / scale_w,
                       StatusCode::InvalidDescription,
                       "upsample2d needs scaled extents that fit in 64 bits; got a {}x{} input "
                       "scaled by {}x{}",
                       height, width, scale_h, scale_w);

            return SpatialExtents{height * scale_h, width * scale_w};
        }

        bool is_legal_leaky_relu_slope(double slope) noexcept
        {
            return slope > 0.0 && slope < 1.0;
        }

        ValueID GraphBuilder::declare(Shape shape, DType dtype, Lifetime lifetime,
                                      std::string_view debug_name) const
        {
            return graph_->add_value(shape, dtype, lifetime, debug_name);
        }

        ValueID GraphBuilder::declare_like(ValueID like, Shape shape, DType dtype,
                                           Lifetime lifetime, std::string_view debug_name) const noexcept
        {
            const ValueID out = declare(shape, dtype, lifetime, debug_name);
            graph_->value(out).layout = graph_->value(like).layout;
            return out;
        }

        Status GraphBuilder::require_same(ValueID a, ValueID b, std::string_view what) const
        {
            const Value& va = graph_->value(a);
            const Value& vb = graph_->value(b);

            SA_FAIL_IF(va.shape != vb.shape, StatusCode::InvalidDescription,
                       "{} needs equally shaped operands; got {} and {}",
                       what, va.shape.to_string(), vb.shape.to_string());
            SA_FAIL_IF(va.dtype != vb.dtype, StatusCode::InvalidDescription,
                       "{} needs operands of one element type; got {} and {}",
                       what, dtype_name(va.dtype), dtype_name(vb.dtype));
            return Status();
        }

        ValueID GraphBuilder::input(Shape shape, std::string_view debug_name, DType dtype) const noexcept
        {
            const ValueID id = declare(shape, dtype, Lifetime::Input, debug_name);
            graph_->add_node(Ops::K_LEAF.id, {}, {id});
            return id;
        }

        ValueID GraphBuilder::parameter(Shape shape, std::string_view debug_name, DType dtype) const noexcept
        {
            const ValueID id = declare(shape, dtype, Lifetime::Parameter, debug_name);
            graph_->value(id).requires_grad = true;
            graph_->add_node(Ops::K_LEAF.id, {}, {id});
            return id;
        }

        ValueID GraphBuilder::buffer(Shape shape, std::string_view debug_name, DType dtype) const noexcept
        {
            const ValueID id = declare(shape, dtype, Lifetime::Buffer, debug_name);
            graph_->add_node(Ops::K_LEAF.id, {}, {id});
            return id;
        }

        ValueID GraphBuilder::like(ValueID source, std::string_view debug_name) const noexcept
        {
            const Value& v = graph_->value(source);
            return declare_like(source, v.shape, v.dtype, v.lifetime, debug_name);
        }

        Traced GraphBuilder::matmul(const Traced& left, const Traced& right, bool transpose_a,
                                    bool transpose_b) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID a, left);
            SA_TRY_ASSIGN(const ValueID b, right);

            const Value& va = graph_->value(a);
            const Value& vb = graph_->value(b);
            const int32_t rank = va.shape.rank();

            SA_REFUSE_IF(*this, (rank != 2 && rank != 3) || vb.shape.rank() != rank,
                         "MATMUL needs two rank-2 operands or two rank-3 batches; got {} and {}",
                         va.shape.to_string(), vb.shape.to_string());
            SA_REFUSE_IF(*this, va.dtype != vb.dtype,
                         "MATMUL needs operands of one element type; got {} and {}",
                         dtype_name(va.dtype), dtype_name(vb.dtype));

            // A rank-3 operand is [B, rows, cols]; the matrix axes start at `first`.
            const int32_t first = rank - 2;
            const int64_t m = transpose_a ? va.shape[first + 1] : va.shape[first];
            const int64_t ka = transpose_a ? va.shape[first] : va.shape[first + 1];
            const int64_t kb = transpose_b ? vb.shape[first + 1] : vb.shape[first];
            const int64_t n = transpose_b ? vb.shape[first] : vb.shape[first + 1];

            SA_REFUSE_IF(*this, ka != kb,
                         "MATMUL contracts {} against {}; the inner extents must agree "
                         "(operands {} and {}, transposed {}/{})",
                         ka, kb, va.shape.to_string(), vb.shape.to_string(),
                         transpose_a, transpose_b);
            SA_REFUSE_IF(*this, rank == 3 && va.shape[0] != vb.shape[0],
                         "MATMUL batches must agree; got {} and {}",
                         va.shape.to_string(), vb.shape.to_string());

            // The shape is read before declare_like, which may grow the table va and vb refer to.
            const Shape product = rank == 3 ? shape_of(va.shape[0], m, n) : shape_of(m, n);

            // Propagate layout from operand to trigger build-time checks across contractions.
            const ValueID out = declare_like(a, product, va.dtype, Lifetime::Activation, "matmul");

            Attributes attributes{};
            attributes.values[0] = transpose_a ? 1.0 : 0.0;
            attributes.values[1] = transpose_b ? 1.0 : 0.0;

            graph_->add_node(Ops::K_MATMUL.id, {a, b}, {out}, attributes);
            return out;
        }

        Traced GraphBuilder::bias_add(const Traced& operand, const Traced& offsets) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);
            SA_TRY_ASSIGN(const ValueID bias, offsets);

            const Value& vx = graph_->value(x);
            const Value& vb = graph_->value(bias);

            SA_REFUSE_IF(*this, vx.shape.rank() != 2,
                         "BIAS_ADD needs a rank-2 left operand; got {}", vx.shape.to_string());
            SA_REFUSE_IF(*this, vb.shape.rank() != 1,
                         "BIAS_ADD needs a rank-1 bias; got {}", vb.shape.to_string());
            SA_REFUSE_IF(*this, vb.shape[0] != vx.shape[1],
                         "BIAS_ADD bias has {} entries but {} has {} columns",
                         vb.shape[0], vx.shape.to_string(), vx.shape[1]);
            SA_REFUSE_IF(*this, vx.dtype != vb.dtype,
                         "BIAS_ADD needs operands of one element type; got {} and {}",
                         dtype_name(vx.dtype), dtype_name(vb.dtype));

            const ValueID out = declare_like(x, vx.shape, vx.dtype, Lifetime::Activation,
                                             "bias_add");
            graph_->add_node(Ops::K_BIAS_ADD.id, {x, bias}, {out});
            return out;
        }

        Traced GraphBuilder::sum_rows(const Traced& operand) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& vx = graph_->value(x);
            SA_REFUSE_IF(*this, vx.shape.rank() != 2,
                         "SUM_ROWS needs a rank-2 operand; got {}", vx.shape.to_string());

            const ValueID out = declare_like(x, shape_of(vx.shape[1]), vx.dtype,
                                             Lifetime::Activation, "sum_rows");
            graph_->add_node(Ops::K_SUM_ROWS.id, {x}, {out});
            return out;
        }

        Traced GraphBuilder::gather_rows(const Traced& source, const Traced& index) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID table, source);
            SA_TRY_ASSIGN(const ValueID indices, index);

            // Both descriptions are copied; declaring the result grows the value table.
            const Shape table_shape = graph_->value(table).shape;
            const DType table_dtype = graph_->value(table).dtype;
            const Shape index_shape = graph_->value(indices).shape;
            const DType index_dtype = graph_->value(indices).dtype;

            SA_REFUSE_IF(*this, table_shape.rank() != 2,
                         "gather_rows needs a rank-2 [V, D] table; got {}",
                         table_shape.to_string());
            SA_REFUSE_IF(*this, !is_real_float(table_dtype),
                         "gather_rows needs a half, float32 or float64 table; got {}",
                         dtype_name(table_dtype));
            SA_REFUSE_IF(*this, !is_index_dtype(index_dtype),
                         "gather_rows needs an INT32 or INT64 index; got {}",
                         dtype_name(index_dtype));
            SA_REFUSE_IF(*this, index_shape.rank() < 1 || index_shape.rank() >= K_MAX_RANK,
                         "gather_rows needs an index of rank 1 to {}, so the result fits rank "
                         "{}; got {}",
                         K_MAX_RANK - 1, K_MAX_RANK, index_shape.to_string());

            const ValueID out = declare_like(table, with_last_axis(index_shape, table_shape[1]),
                                             table_dtype, Lifetime::Activation, "gather_rows");
            graph_->add_node(Ops::K_GATHER_ROWS.id, {table, indices}, {out});
            return out;
        }

        Traced GraphBuilder::scatter_add_rows(const Traced& source, const Traced& index,
                                              int64_t table_rows) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID rows, source);
            SA_TRY_ASSIGN(const ValueID indices, index);

            // Both descriptions are copied; declaring the result grows the value table.
            const Shape row_shape = graph_->value(rows).shape;
            const DType row_dtype = graph_->value(rows).dtype;
            const Shape index_shape = graph_->value(indices).shape;
            const DType index_dtype = graph_->value(indices).dtype;

            SA_REFUSE_IF(*this, row_shape.rank() < 2,
                         "scatter_add_rows needs [..., D] rows of rank 2 or more; got {}",
                         row_shape.to_string());
            SA_REFUSE_IF(*this, !is_real_float(row_dtype),
                         "scatter_add_rows needs half, float32 or float64 rows; got {}",
                         dtype_name(row_dtype));
            SA_REFUSE_IF(*this, !is_index_dtype(index_dtype),
                         "scatter_add_rows needs an INT32 or INT64 index; got {}",
                         dtype_name(index_dtype));

            const int64_t width = row_shape[row_shape.rank() - 1];
            SA_REFUSE_IF(*this, index_shape.rank() != row_shape.rank() - 1
                                    || with_last_axis(index_shape, width) != row_shape,
                         "scatter_add_rows needs one index per row; rows of {} take an index "
                         "shaped like them without the last axis, and got {}",
                         row_shape.to_string(), index_shape.to_string());
            SA_REFUSE_IF(*this, table_rows < 1,
                         "scatter_add_rows needs a table of at least one row; got a table of {} "
                         "rows",
                         table_rows);

            const ValueID out = declare_like(rows, shape_of(table_rows, width), row_dtype,
                                             Lifetime::Activation, "scatter_add_rows");
            graph_->add_node(Ops::K_SCATTER_ADD_ROWS.id, {rows, indices}, {out});
            return out;
        }

        Traced GraphBuilder::take_along(const Traced& source, const Traced& index) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID values, source);
            SA_TRY_ASSIGN(const ValueID picks, index);

            // Both descriptions are copied; declaring the result grows the value table.
            const Shape value_shape = graph_->value(values).shape;
            const DType value_dtype = graph_->value(values).dtype;
            const Shape index_shape = graph_->value(picks).shape;
            const DType index_dtype = graph_->value(picks).dtype;

            SA_REFUSE_IF(*this, value_shape.rank() != 2,
                         "take_along needs [R, C] values of rank 2; got {}",
                         value_shape.to_string());
            SA_REFUSE_IF(*this, !is_real_float(value_dtype),
                         "take_along needs half, float32 or float64 values; got {}",
                         dtype_name(value_dtype));
            SA_REFUSE_IF(*this, !is_index_dtype(index_dtype),
                         "take_along needs an INT32 or INT64 index; got {}",
                         dtype_name(index_dtype));
            SA_REFUSE_IF(*this, index_shape != shape_of(value_shape[0]),
                         "take_along needs one index per row; values of {} take an index of [{}] "
                         "and got {}",
                         value_shape.to_string(), value_shape[0], index_shape.to_string());

            const ValueID out = declare_like(values, shape_of(value_shape[0]), value_dtype,
                                             Lifetime::Activation, "take_along");
            graph_->add_node(Ops::K_TAKE_ALONG.id, {values, picks}, {out});
            return out;
        }

        Traced GraphBuilder::put_along(const Traced& source, const Traced& index,
                                       int64_t columns) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID picked, source);
            SA_TRY_ASSIGN(const ValueID picks, index);

            // Both descriptions are copied; declaring the result grows the value table.
            const Shape picked_shape = graph_->value(picked).shape;
            const DType picked_dtype = graph_->value(picked).dtype;
            const Shape index_shape = graph_->value(picks).shape;
            const DType index_dtype = graph_->value(picks).dtype;

            SA_REFUSE_IF(*this, picked_shape.rank() != 1,
                         "put_along needs a rank-1 [R] picked value; got {}",
                         picked_shape.to_string());
            SA_REFUSE_IF(*this, !is_real_float(picked_dtype),
                         "put_along needs a half, float32 or float64 picked value; got {}",
                         dtype_name(picked_dtype));
            SA_REFUSE_IF(*this, !is_index_dtype(index_dtype),
                         "put_along needs an INT32 or INT64 index; got {}",
                         dtype_name(index_dtype));
            SA_REFUSE_IF(*this, index_shape != picked_shape,
                         "put_along needs one index per picked element; a picked value of {} "
                         "takes an index of the same shape and got {}",
                         picked_shape.to_string(), index_shape.to_string());
            SA_REFUSE_IF(*this, columns < 1,
                         "put_along needs a result of at least one column; got {} columns",
                         columns);

            const ValueID out = declare_like(picked, shape_of(picked_shape[0], columns),
                                             picked_dtype, Lifetime::Activation, "put_along");

            Attributes attributes{};
            attributes.values[0] = static_cast<double>(columns);
            graph_->add_node(Ops::K_PUT_ALONG.id, {picked, picks}, {out}, attributes);
            return out;
        }

        Traced GraphBuilder::argmax_rows(const Traced& operand) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            // The description is copied; declaring the result grows the value table.
            const Shape shape = graph_->value(x).shape;
            const DType dtype = graph_->value(x).dtype;

            SA_REFUSE_IF(*this, shape.rank() != 2 || shape.num_elements() < 1,
                         "argmax_rows needs a non-empty [R, C] value of rank 2; got {}",
                         shape.to_string());
            SA_REFUSE_IF(*this, !is_real_float(dtype),
                         "argmax_rows needs a half, float32 or float64 value; got {}",
                         dtype_name(dtype));

            const ValueID out = declare_like(x, shape_of(shape[0]), DType::Int64,
                                             Lifetime::Activation, "argmax_rows");
            graph_->add_node(Ops::K_ARGMAX_ROWS.id, {x}, {out});
            return out;
        }

        Traced GraphBuilder::broadcast(OpID op, const Traced& operand, const Traced& vector,
                                       BroadcastSide side, std::string_view what) const
        {
            SA_TRY_ASSIGN(const ValueID x, operand);
            SA_TRY_ASSIGN(const ValueID v, vector);

            // Both descriptions are copied; declaring the result grows the value table.
            const Shape x_shape = graph_->value(x).shape;
            const DType x_dtype = graph_->value(x).dtype;
            const Shape v_shape = graph_->value(v).shape;
            const DType v_dtype = graph_->value(v).dtype;

            SA_REFUSE_IF(*this, !is_real_float(x_dtype),
                         "{} needs a half, float32 or float64 tensor; got {}", what,
                         dtype_name(x_dtype));
            SA_REFUSE_IF(*this, v_dtype != x_dtype,
                         "{} needs a vector of the tensor's element type; got {} and {}", what,
                         dtype_name(x_dtype), dtype_name(v_dtype));
            SA_REFUSE_IF(*this, !is_side_of(x_shape, v_shape, side),
                         "{} needs a vector whose shape is {} of the tensor's; got {} against {}",
                         what, side_name(side), v_shape.to_string(), x_shape.to_string());

            const ValueID out = declare_like(x, x_shape, x_dtype, Lifetime::Activation,
                                             Ops::name_of(op));
            graph_->add_node(op, {x, v}, {out}, side_attributes(side));
            return out;
        }

        Traced GraphBuilder::broadcast_add(const Traced& x, const Traced& vector,
                                           BroadcastSide side) const noexcept
        {
            return broadcast(Ops::K_BROADCAST_ADD.id, x, vector, side, "broadcast_add");
        }

        Traced GraphBuilder::broadcast_sub(const Traced& x, const Traced& vector,
                                           BroadcastSide side) const noexcept
        {
            return broadcast(Ops::K_BROADCAST_SUB.id, x, vector, side, "broadcast_sub");
        }

        Traced GraphBuilder::broadcast_mul(const Traced& x, const Traced& vector,
                                           BroadcastSide side) const noexcept
        {
            return broadcast(Ops::K_BROADCAST_MUL.id, x, vector, side, "broadcast_mul");
        }

        Traced GraphBuilder::broadcast_div(const Traced& x, const Traced& vector,
                                           BroadcastSide side) const noexcept
        {
            return broadcast(Ops::K_BROADCAST_DIV.id, x, vector, side, "broadcast_div");
        }

        Traced GraphBuilder::fake_quantize(const Traced& x, const Traced& scale,
                                           const FakeQuantGrid& grid) const noexcept
        {
            return quantization(Ops::K_FAKE_QUANTIZE.id, x, scale, grid, "fake_quantize");
        }

        Traced GraphBuilder::fake_quantize_mask(const Traced& x, const Traced& scale,
                                                const FakeQuantGrid& grid) const noexcept
        {
            return quantization(Ops::K_FAKE_QUANTIZE_MASK.id, x, scale, grid,
                                "fake_quantize_mask");
        }

        Traced GraphBuilder::fake_quantize_step(const Traced& x, const Traced& scale,
                                                const FakeQuantGrid& grid) const noexcept
        {
            return quantization(Ops::K_FAKE_QUANTIZE_STEP.id, x, scale, grid,
                                "fake_quantize_step");
        }

        Traced GraphBuilder::quantization(OpID op, const Traced& operand, const Traced& step,
                                          const FakeQuantGrid& grid,
                                          std::string_view what) const
        {
            SA_TRY_ASSIGN(const ValueID x, operand);
            SA_TRY_ASSIGN(const ValueID scale, step);

            // The descriptions are copied; declaring the result grows the value table.
            const Shape shape = graph_->value(x).shape;
            const DType dtype = graph_->value(x).dtype;
            const Value& scales = graph_->value(scale);

            SA_REFUSE_IF(*this, !is_real_float(dtype) || scales.dtype != dtype,
                         "{} needs a floating tensor and a scale of its type; got {} and {}",
                         what, dtype_name(dtype), dtype_name(scales.dtype));
            SA_REFUSE_IF(*this, grid.q_min >= grid.q_max || grid.zero_point < grid.q_min ||
                                    grid.zero_point > grid.q_max,
                         "{}'s grid needs q_min < q_max and a zero point inside it; got {}, {} "
                         "and {}", what, grid.q_min, grid.q_max, grid.zero_point);
            const std::int64_t expected =
                grid.axis == QuantAxis::PerTensor ? 1
                : shape.rank() == 0               ? 0
                : grid.axis == QuantAxis::Leading ? shape[0]
                                                  : shape[shape.rank() - 1];
            SA_REFUSE_IF(*this, scales.shape.rank() != 1 || scales.shape[0] != expected,
                         "{}'s scale must be [{}] against {}; got {}", what, expected,
                         shape.to_string(), scales.shape.to_string());

            const ValueID out = declare_like(x, shape, dtype, Lifetime::Activation, what);
            graph_->add_node(op, {x, scale}, {out}, fake_quant_attributes(grid));
            return out;
        }

        Traced GraphBuilder::sum_along(const Traced& operand, Shape kept,
                                       BroadcastSide side) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            // The description is copied; declaring the result grows the value table.
            const Shape shape = graph_->value(x).shape;
            const DType dtype = graph_->value(x).dtype;

            SA_REFUSE_IF(*this, !is_real_float(dtype),
                         "sum_along needs a half, float32 or float64 tensor; got {}",
                         dtype_name(dtype));
            SA_REFUSE_IF(*this, !is_side_of(shape, kept, side),
                         "sum_along keeps {} of the tensor's shape; got {} against {}",
                         side_name(side), kept.to_string(), shape.to_string());

            const ValueID out = declare_like(x, kept, dtype, Lifetime::Activation, "sum_along");
            graph_->add_node(Ops::K_SUM_ALONG.id, {x}, {out}, side_attributes(side));
            return out;
        }

        Traced GraphBuilder::causal_mask(const Traced& operand, double fill) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID scores, operand);

            // The description is copied; declaring the result grows the value table.
            const Shape shape = graph_->value(scores).shape;
            const DType dtype = graph_->value(scores).dtype;
            const int32_t rank = shape.rank();

            SA_REFUSE_IF(*this, rank < 2 || shape[rank - 1] != shape[rank - 2],
                         "causal_mask needs [..., T, T] scores whose last two extents agree; "
                         "got {}",
                         shape.to_string());
            SA_REFUSE_IF(*this, !is_real_float(dtype),
                         "causal_mask needs half, float32 or float64 scores; got {}",
                         dtype_name(dtype));
            SA_REFUSE_IF(*this, !std::isfinite(fill),
                         "causal_mask needs a finite fill; got {}", fill);

            const ValueID out = declare_like(scores, shape, dtype, Lifetime::Activation,
                                             "causal_mask");

            Attributes attributes{};
            attributes.values[0] = fill;
            graph_->add_node(Ops::K_CAUSAL_MASK.id, {scores}, {out}, attributes);
            return out;
        }

        Traced GraphBuilder::elementwise(OpID op, const Traced& left, const Traced& right,
                                         std::string_view what) const
        {
            SA_TRY_ASSIGN(const ValueID a, left);
            SA_TRY_ASSIGN(const ValueID b, right);
            SA_TRY(observe(require_same(a, b, what)));

            const Value& va = graph_->value(a);
            const ValueID out = declare_like(a, va.shape, va.dtype, Lifetime::Activation,
                                             "elementwise");
            graph_->add_node(op, {a, b}, {out});
            return out;
        }

        Traced GraphBuilder::add(const Traced& a, const Traced& b) const noexcept
        {
            return elementwise(Ops::K_ADD.id, a, b, "ADD");
        }

        Traced GraphBuilder::sub(const Traced& a, const Traced& b) const noexcept
        {
            return elementwise(Ops::K_SUB.id, a, b, "SUB");
        }

        Traced GraphBuilder::mul(const Traced& a, const Traced& b) const noexcept
        {
            return elementwise(Ops::K_MUL.id, a, b, "MUL");
        }

        Traced GraphBuilder::div(const Traced& a, const Traced& b) const noexcept
        {
            return elementwise(Ops::K_DIV.id, a, b, "DIV");
        }

        Traced GraphBuilder::minimum(const Traced& a, const Traced& b) const noexcept
        {
            return elementwise(Ops::K_MINIMUM.id, a, b, "MINIMUM");
        }

        Traced GraphBuilder::maximum(const Traced& a, const Traced& b) const noexcept
        {
            return elementwise(Ops::K_MAXIMUM.id, a, b, "MAXIMUM");
        }

        Traced GraphBuilder::less_equal(const Traced& a, const Traced& b) const noexcept
        {
            return elementwise(Ops::K_LESS_EQUAL.id, a, b, "LESS_EQUAL");
        }

        Traced GraphBuilder::select(const Traced& mask, const Traced& left,
                                    const Traced& right) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID condition, mask);
            SA_TRY_ASSIGN(const ValueID a, left);
            SA_TRY_ASSIGN(const ValueID b, right);
            SA_TRY(observe(require_same(a, b, "SELECT")));
            SA_TRY(observe(require_same(condition, a, "SELECT")));

            const Value& va = graph_->value(a);
            const ValueID out = declare_like(a, va.shape, va.dtype, Lifetime::Activation,
                                             "select");
            graph_->add_node(Ops::K_SELECT.id, {condition, a, b}, {out});
            return out;
        }

        Traced GraphBuilder::scale(const Traced& operand, double alpha) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& vx = graph_->value(x);
            const ValueID out = declare_like(x, vx.shape, vx.dtype, Lifetime::Activation, "scale");

            Attributes attributes{};
            attributes.values[0] = alpha;

            graph_->add_node(Ops::K_SCALE.id, {x}, {out}, attributes);
            return out;
        }

        Traced GraphBuilder::dynamic_scale(const Traced& operand, const Traced& multiplier,
                                           std::string_view debug_name) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);
            SA_TRY_ASSIGN(const ValueID factor, multiplier);

            const Value& vx = graph_->value(x);
            const Value& vf = graph_->value(factor);

            SA_REFUSE_IF(*this, vf.shape.num_elements() != 1,
                         "DYNAMIC_SCALE's factor must be a single element; got {}",
                         vf.shape.to_string());
            SA_REFUSE_IF(*this, vf.dtype != vx.dtype,
                         "DYNAMIC_SCALE multiplies a {} tensor by a {} factor; the two must "
                         "agree, because the kernel multiplies in one element type and a "
                         "widening operand would change the arithmetic without saying so",
                         dtype_name(vx.dtype), dtype_name(vf.dtype));

            const ValueID out = declare_like(x, vx.shape, vx.dtype, Lifetime::Activation,
                                             debug_name);

            graph_->add_node(Ops::K_DYNAMIC_SCALE.id, {x, factor}, {out});
            return out;
        }

        Traced GraphBuilder::unary(OpID op, const Traced& operand) const
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& vx = graph_->value(x);
            const ValueID out = declare_like(x, vx.shape, vx.dtype, Lifetime::Activation,
                                             Ops::name_of(op));
            graph_->add_node(op, {x}, {out});
            return out;
        }

        Traced GraphBuilder::exp(const Traced& x) const noexcept
        {
            return unary(Ops::K_EXP.id, x);
        }

        Traced GraphBuilder::sqrt(const Traced& x) const noexcept
        {
            return unary(Ops::K_SQRT.id, x);
        }

        Traced GraphBuilder::log(const Traced& x) const noexcept
        {
            return unary(Ops::K_LOG.id, x);
        }

        Traced GraphBuilder::pow(const Traced& operand, double exponent) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);
            SA_REFUSE_IF(*this, !std::isfinite(exponent),
                         "pow needs a finite exponent; got {}", exponent);

            const Value& in = graph_->value(x);
            const ValueID out = declare_like(x, in.shape, in.dtype, Lifetime::Activation, "pow");

            Attributes attributes{};
            attributes.values[0] = exponent;
            graph_->add_node(Ops::K_POW.id, {x}, {out}, attributes);
            return out;
        }

        Traced GraphBuilder::relu(const Traced& x) const noexcept
        {
            return unary(Ops::K_RELU.id, x);
        }

        Traced GraphBuilder::gelu(const Traced& x) const noexcept
        {
            return unary(Ops::K_GELU.id, x);
        }

        Traced GraphBuilder::sigmoid(const Traced& x) const noexcept
        {
            return unary(Ops::K_SIGMOID.id, x);
        }

        Traced GraphBuilder::tanh(const Traced& x) const noexcept
        {
            return unary(Ops::K_TANH.id, x);
        }

        Traced GraphBuilder::abs(const Traced& x) const noexcept
        {
            return unary(Ops::K_ABS.id, x);
        }

        Traced GraphBuilder::atan(const Traced& x) const noexcept
        {
            return unary(Ops::K_ATAN.id, x);
        }

        Traced GraphBuilder::softplus(const Traced& x) const noexcept
        {
            return unary(Ops::K_SOFTPLUS.id, x);
        }

        Traced GraphBuilder::silu(const Traced& x) const noexcept
        {
            return unary(Ops::K_SILU.id, x);
        }

        Traced GraphBuilder::mish(const Traced& x) const noexcept
        {
            return unary(Ops::K_MISH.id, x);
        }

        Traced GraphBuilder::leaky_relu(const Traced& operand, double slope) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);
            SA_REFUSE_IF(*this, !is_legal_leaky_relu_slope(slope),
                         "leaky_relu's slope must be in (0, 1); got {}. At 0 it is a ReLU "
                         "and at 1 it is the identity, and both would make the "
                         "output-reading gradient (ops.hpp's ACTIVATIONS) unsound.",
                         slope);

            const Value& in = graph_->value(x);
            const ValueID out = declare_like(x, in.shape, in.dtype, Lifetime::Activation,
                                             "leaky_relu");

            Attributes a{};
            a.values[0] = slope;
            graph_->add_node(Ops::K_LEAKY_RELU.id, {x}, {out}, a);
            return out;
        }

        ValueID GraphBuilder::zeros(Shape shape, DType dtype) const noexcept
        {
            // Zero emitter has no inputs to inherit layout from; consumers use zeros_like.
            const ValueID out = declare(shape, dtype, Lifetime::Activation, "zeros");
            graph_->add_node(Ops::K_ZERO.id, {}, {out});
            return out;
        }

        Traced GraphBuilder::zeros_like(const Traced& source, Shape shape, DType dtype) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID like, source);

            const ValueID out = zeros(shape, dtype);
            graph_->value(out).layout = graph_->value(like).layout;
            return out;
        }

        Traced GraphBuilder::constant(Shape shape, double value, DType dtype) const noexcept
        {
            SA_REFUSE_IF(*this, !is_real_float(dtype),
                         "CONSTANT fills a real floating tensor (half, float32, float64); got {}",
                         dtype_name(dtype));

            const ValueID out = declare(shape, dtype, Lifetime::Activation, "constant");

            Attributes attributes{};
            attributes.values[0] = value;

            graph_->add_node(Ops::K_CONSTANT.id, {}, {out}, attributes);
            return out;
        }

        Traced GraphBuilder::constant_like(const Traced& operand, double value) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            // The description is held by value; constant() grows the table a reference points into.
            const Value described = graph_->value(x);

            SA_TRY_ASSIGN(const ValueID out, constant(described.shape, value, described.dtype));
            graph_->value(out).layout = described.layout;
            return out;
        }

        Traced GraphBuilder::activation_backward(OpID op, const Traced& gradient,
                                                 const Traced& forward,
                                                 const Attributes& attributes) const noexcept
        {
            SA_FATAL_IF(!Ops::is_activation_backward(op),
                        "{} is not an activation gradient", Ops::name_of(op));
            SA_TRY_ASSIGN(const ValueID dy, gradient);
            SA_TRY_ASSIGN(const ValueID primal, forward);

            // Verify slope explicitly to prevent silent emission of standard ReLU gradients.
            if (op == Ops::K_LEAKY_RELU_BACKWARD.id)
            {
                const double slope = attributes.get(0);
                SA_REFUSE_IF(*this, !is_legal_leaky_relu_slope(slope),
                             "LEAKY_RELU_BACKWARD's slope (attribute slot 0) must be in (0, 1); "
                             "got {}. An absent or out-of-range slope would silently emit a "
                             "plain-ReLU gradient instead of the leaky one that was asked for.",
                             slope);
            }

            SA_TRY(observe(require_same(dy, primal, Ops::name_of(op))));

            // Gradients inherit primal layout to ensure layout uniformity across backward nodes.
            const Value& v = graph_->value(dy);
            const ValueID out = declare_like(dy, v.shape, v.dtype, Lifetime::Activation,
                                             Ops::name_of(op));
            graph_->add_node(op, {dy, primal}, {out}, attributes);
            return out;
        }

        Traced GraphBuilder::log_softmax(const Traced& operand) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& vx = graph_->value(x);
            SA_REFUSE_IF(*this, vx.shape.rank() != 2,
                         "LOG_SOFTMAX needs a rank-2 operand; got {}", vx.shape.to_string());

            const ValueID out = declare_like(x, vx.shape, vx.dtype, Lifetime::Activation,
                                             "log_softmax");
            graph_->add_node(Ops::K_LOG_SOFTMAX.id, {x}, {out});
            return out;
        }

        Traced GraphBuilder::softmax(const Traced& operand) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            // Shapes are copied out: a declaration below grows the table a reference points into.
            const Shape in = graph_->value(x).shape;
            SA_REFUSE_IF(*this, in.rank() < 2, "softmax needs a rank-2 or higher operand; got {}",
                         in.to_string());

            // Every axis but the last is a row; LOG_SOFTMAX normalises each row.
            int64_t rows = 1;
            for (int32_t axis = 0; axis + 1 < in.rank(); ++axis)
                rows *= in[axis];

            const Traced flat = reshape(x, shape_of(rows, in[in.rank() - 1]));
            return reshape(exp(log_softmax(flat)), in);
        }

        Traced GraphBuilder::log_softmax_backward(const Traced& gradient,
                                                  const Traced& forward) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID dy, gradient);
            SA_TRY_ASSIGN(const ValueID log_probs, forward);

            // The description is copied; declaring the result grows the value table.
            const Shape shape = graph_->value(log_probs).shape;
            const DType dtype = graph_->value(log_probs).dtype;
            const Shape dy_shape = graph_->value(dy).shape;
            const DType dy_dtype = graph_->value(dy).dtype;

            SA_REFUSE_IF(*this, shape.rank() != 2,
                         "log_softmax_backward needs rank-2 log-probabilities; got {}",
                         shape.to_string());
            SA_REFUSE_IF(*this, !is_real_float(dtype),
                         "log_softmax_backward needs half, float32 or float64 log-probabilities; "
                         "got {}",
                         dtype_name(dtype));
            SA_REFUSE_IF(*this, dy_shape != shape || dy_dtype != dtype,
                         "log_softmax_backward over log-probabilities of {} of {} needs a "
                         "gradient like them; got {} of {}",
                         shape.to_string(), dtype_name(dtype), dy_shape.to_string(),
                         dtype_name(dy_dtype));

            const ValueID out = declare_like(dy, shape, dtype, Lifetime::Activation,
                                             "log_softmax_backward");
            graph_->add_node(Ops::K_LOG_SOFTMAX_BACKWARD.id, {dy, log_probs}, {out});
            return out;
        }

        Traced GraphBuilder::nll_loss(const Traced& forward, const Traced& target) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID log_probs, forward);
            SA_TRY_ASSIGN(const ValueID one_hot, target);
            SA_TRY(observe(require_same(log_probs, one_hot, "NLL_LOSS")));

            const Value& v = graph_->value(log_probs);
            SA_REFUSE_IF(*this, v.shape.rank() != 2,
                         "NLL_LOSS needs rank-2 operands; got {}", v.shape.to_string());

            const ValueID out = declare_like(log_probs, shape_of(1), v.dtype, Lifetime::Activation,
                                             "loss");
            graph_->add_node(Ops::K_NLL_LOSS.id, {log_probs, one_hot}, {out});
            return out;
        }

        Traced GraphBuilder::logistic_loss(const Traced& predictions, const Traced& target,
                                           const Traced& weight) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID logits, predictions);
            SA_TRY_ASSIGN(const ValueID targets, target);
            SA_TRY_ASSIGN(const ValueID weights, weight);
            SA_TRY(require_logistic_operands(logits, targets, weights));

            const DType dtype = graph_->value(logits).dtype;
            const ValueID loss =
                declare(shape_of(1), dtype, Lifetime::Activation, "logistic_loss");
            std::vector<ValueID> inputs = {logits, targets};
            if (weights != K_NO_VALUE)
                inputs.push_back(weights);
            graph_->add_node(Ops::K_LOGISTIC_LOSS.id, std::move(inputs), {loss});
            return loss;
        }

        Traced GraphBuilder::logistic_loss_backward(const Traced& gradient,
                                                    const Traced& predictions,
                                                    const Traced& target,
                                                    const Traced& weight) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID dloss, gradient);
            SA_TRY_ASSIGN(const ValueID logits, predictions);
            SA_TRY_ASSIGN(const ValueID targets, target);
            SA_TRY_ASSIGN(const ValueID weights, weight);
            SA_TRY(require_logistic_operands(logits, targets, weights));

            // A declaration grows the value table, so the description is held by value.
            const Shape shape = graph_->value(logits).shape;
            const DType dtype = graph_->value(logits).dtype;
            SA_TRY(require_loss_gradient(dloss, dtype, "logistic_loss_backward"));

            const ValueID dlogits =
                declare_like(logits, shape, dtype, Lifetime::Activation, "logistic_dlogits");
            std::vector<ValueID> inputs = {dloss, logits, targets};
            if (weights != K_NO_VALUE)
                inputs.push_back(weights);
            graph_->add_node(Ops::K_LOGISTIC_LOSS_BACKWARD.id, std::move(inputs), {dlogits});
            return dlogits;
        }

        Result<FreeBoxLoss> GraphBuilder::free_box_loss(const FreeBoxValues& values) const noexcept
        {
            SA_TRY(require_box_values(values));

            const DType dtype = graph_->value(values.boxes).dtype;
            FreeBoxLoss loss;
            loss.box = declare(shape_of(1), dtype, Lifetime::Activation, "box_loss");
            std::vector<ValueID> inputs = {values.boxes, values.mask, values.weight,
                                           values.targets, values.points};
            std::vector<ValueID> outputs = {loss.box};
            if (values.bin_weights != K_NO_VALUE)
            {
                loss.distribution =
                    declare(shape_of(1), dtype, Lifetime::Activation, "distribution_loss");
                inputs.push_back(values.bin_weights);
                outputs.push_back(loss.distribution);
            }

            graph_->add_node(Ops::K_FREE_BOX_LOSS.id, std::move(inputs), std::move(outputs));
            return loss;
        }

        Traced GraphBuilder::free_box_loss_backward(
            const FreeBoxValues& values, const Traced& box_gradient,
            const Traced& distribution_gradient) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID dbox, box_gradient);
            SA_TRY_ASSIGN(const ValueID ddistribution, distribution_gradient);
            SA_TRY(require_box_values(values));

            // A declaration grows the value table, so the description is held by value.
            const Shape shape = graph_->value(values.boxes).shape;
            const DType dtype = graph_->value(values.boxes).dtype;
            SA_TRY(require_loss_gradient(dbox, dtype, "free_box_loss_backward"));

            const bool distributed = values.bin_weights != K_NO_VALUE;
            SA_REFUSE_IF(*this, distributed != (ddistribution != K_NO_VALUE),
                         "free_box_loss_backward reads a distribution gradient exactly when it "
                         "reads bin weights; got bin weights: {}, gradient: {}",
                         distributed, ddistribution != K_NO_VALUE);

            std::vector<ValueID> inputs = {values.boxes, values.mask, values.weight,
                                           values.targets, values.points};
            if (distributed)
            {
                SA_TRY(require_loss_gradient(ddistribution, dtype, "free_box_loss_backward"));
                inputs.push_back(values.bin_weights);
            }
            inputs.push_back(dbox);
            if (distributed)
                inputs.push_back(ddistribution);

            const ValueID dboxes =
                declare_like(values.boxes, shape, dtype, Lifetime::Activation, "box_loss_dboxes");
            graph_->add_node(Ops::K_FREE_BOX_LOSS_BACKWARD.id, std::move(inputs), {dboxes});
            return dboxes;
        }

        Traced GraphBuilder::free_box_decode(const Traced& operand, double stride) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID sides, operand);

            // The description is copied; declaring the result grows the value table.
            const Shape shape = graph_->value(sides).shape;
            const DType dtype = graph_->value(sides).dtype;
            SA_REFUSE_IF(*this, shape.rank() != 4 || shape.num_elements() < 1 || shape[3] % 4 != 0,
                         "free_box_decode needs a non-empty [B, H, W, 4 * bins] value; got {}",
                         shape.to_string());
            SA_REFUSE_IF(*this, dtype != DType::Float32,
                         "free_box_decode needs a float32 value; got {}", dtype_name(dtype));
            SA_REFUSE_IF(*this, !std::isfinite(stride) || !(stride > 0.0),
                         "free_box_decode needs a stride above 0; got {}", stride);

            const ValueID boxes = declare(shape_of(shape[0] * shape[1] * shape[2], 4), dtype,
                                          Lifetime::Activation, "free_box_decode");
            Attributes attributes{};
            attributes.values[0] = stride;
            graph_->add_node(Ops::K_FREE_BOX_DECODE.id, {sides}, {boxes}, attributes);
            return boxes;
        }

        Result<AnchorDetections> GraphBuilder::anchor_decode(const Traced& operand,
                                                             std::int64_t classes,
                                                             const AnchorSlot& slot) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID head, operand);

            // The description is copied; declaring a result grows the value table.
            const Shape shape = graph_->value(head).shape;
            const DType dtype = graph_->value(head).dtype;
            SA_REFUSE_IF(*this, shape.rank() != 4 || shape.num_elements() < 1,
                         "anchor_decode needs a non-empty [B, H, W, C] head; got {}",
                         shape.to_string());
            SA_REFUSE_IF(*this, dtype != DType::Float32,
                         "anchor_decode needs a float32 head; got {}", dtype_name(dtype));

            const std::int64_t entries = K_ANCHOR_ENTRIES + classes;
            SA_REFUSE_IF(*this,
                         classes < 1 || shape[3] % entries != 0 || slot.slot < 0 ||
                             slot.slot >= shape[3] / entries,
                         "anchor_decode of slot {} with {} classes does not fit a head of {} "
                         "channels",
                         slot.slot, classes, shape[3]);
            for (const double extent : {slot.scale_xy, slot.stride_x, slot.stride_y,
                                        slot.anchor_width, slot.anchor_height})
            {
                SA_REFUSE_IF(*this, !std::isfinite(extent) || !(extent > 0.0),
                             "anchor_decode needs a scale, strides and anchor sides above 0; got {}",
                             extent);
            }

            const std::int64_t rows = shape[0] * shape[1] * shape[2];
            AnchorDetections found;
            found.boxes = declare(shape_of(rows, 4), dtype, Lifetime::Activation, "anchor_boxes");
            found.scores =
                declare(shape_of(rows, classes), dtype, Lifetime::Activation, "anchor_scores");
            found.best = declare(shape_of(rows), dtype, Lifetime::Activation, "anchor_best");
            graph_->add_node(Ops::K_ANCHOR_DECODE.id, {head},
                             {found.boxes, found.scores, found.best},
                             anchor_slot_attributes(slot));
            return found;
        }

        Traced GraphBuilder::top_rows(const Traced& operand, std::int64_t kept) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID values, operand);

            // The description is copied; declaring the result grows the value table.
            const Shape shape = graph_->value(values).shape;
            const DType dtype = graph_->value(values).dtype;
            SA_REFUSE_IF(*this, shape.rank() != 2 || shape.num_elements() < 1,
                         "top_rows needs a non-empty [R, C] value of rank 2; got {}",
                         shape.to_string());
            SA_REFUSE_IF(*this, dtype != DType::Float32, "top_rows needs a float32 value; got {}",
                         dtype_name(dtype));
            SA_REFUSE_IF(*this, kept < 1 || kept > shape[1],
                         "top_rows keeps 1 to {} positions of a row; got {}", shape[1], kept);

            const ValueID positions = declare(shape_of(shape[0], kept), DType::Int64,
                                              Lifetime::Activation, "top_rows");
            graph_->add_node(Ops::K_TOP_ROWS.id, {values}, {positions});
            return positions;
        }

        Status GraphBuilder::require_logistic_operands(ValueID logits, ValueID targets,
                                                       ValueID weights) const
        {
            const DType dtype = graph_->value(logits).dtype;
            SA_REFUSE_IF(*this, !is_real_float(dtype),
                         "LOGISTIC_LOSS needs half, float32 or float64 logits; got {}",
                         dtype_name(dtype));
            SA_TRY(observe(require_same(logits, targets, "LOGISTIC_LOSS")));
            if (weights != K_NO_VALUE)
                SA_TRY(observe(require_same(logits, weights, "LOGISTIC_LOSS")));
            return Status();
        }

        Status GraphBuilder::require_loss_gradient(ValueID gradient, DType dtype,
                                                   std::string_view what) const
        {
            SA_REFUSE_IF(*this, gradient == K_NO_VALUE, "{} needs the gradient of its loss", what);

            const Value& held = graph_->value(gradient);
            SA_REFUSE_IF(*this, held.shape.num_elements() != 1 || held.dtype != dtype,
                         "{} needs a 1-element {} gradient; got {} of {}", what,
                         dtype_name(dtype), held.shape.to_string(), dtype_name(held.dtype));
            return Status();
        }

        Status GraphBuilder::require_box_values(const FreeBoxValues& values) const
        {
            constexpr int64_t K_SIDES = 4;
            constexpr int64_t K_POINT_VALUES = 2;

            for (const ValueID id : {values.boxes, values.mask, values.weight, values.targets,
                                     values.points})
                SA_REFUSE_IF(*this, id == K_NO_VALUE,
                             "FREE_BOX_LOSS needs its boxes, mask, weight, targets and points");

            const Value& boxes = graph_->value(values.boxes);
            const Shape& port = boxes.shape;
            SA_REFUSE_IF(*this, port.rank() != 4 || port[3] < K_SIDES || port[3] % K_SIDES != 0,
                         "FREE_BOX_LOSS needs [B, H, W, 4 * bins] boxes; got {}",
                         port.to_string());
            SA_REFUSE_IF(*this, !is_real_float(boxes.dtype),
                         "FREE_BOX_LOSS needs half, float32 or float64 boxes; got {}",
                         dtype_name(boxes.dtype));
            SA_REFUSE_IF(*this, (port[3] > K_SIDES) != (values.bin_weights != K_NO_VALUE),
                         "FREE_BOX_LOSS reads bin weights exactly when a side has several bins; "
                         "got {} boxes and bin weights: {}",
                         port.to_string(), values.bin_weights != K_NO_VALUE);

            struct Leaf
            {
                ValueID id;            /**< The value; may be absent. */
                int64_t channels;      /**< The extent of its last axis. */
                std::string_view name; /**< What a refusal calls it. */
            };
            const Leaf leaves[] = {
                {values.mask, K_SIDES, "mask"},
                {values.weight, 1, "weight"},
                {values.targets, K_SIDES, "targets"},
                {values.points, K_POINT_VALUES, "points"},
                {values.bin_weights, port[3], "bin weights"}};
            for (const Leaf& leaf : leaves)
            {
                if (leaf.id == K_NO_VALUE)
                    continue;

                const Value& held = graph_->value(leaf.id);
                const Shape expected{port[0], port[1], port[2], leaf.channels};
                SA_REFUSE_IF(*this, held.shape != expected || held.dtype != boxes.dtype,
                             "FREE_BOX_LOSS needs {} of {} as its {}; got {} of {}",
                             expected.to_string(), dtype_name(boxes.dtype), leaf.name,
                             held.shape.to_string(), dtype_name(held.dtype));
            }
            return Status();
        }

        Traced GraphBuilder::cast(const Traced& operand, DType dtype,
                                  std::string_view debug_name) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& vx = graph_->value(x);

            SA_REFUSE_IF(*this, !is_real_float(vx.dtype) || !is_real_float(dtype),
                         "CAST converts between the real floating types only (half, float32, "
                         "float64) and was asked for {} -> {}. A complex operand has no single "
                         "real value to narrow to, and a float-to-integer conversion is a "
                         "rounding policy this library is not entitled to choose for a caller.",
                         dtype_name(vx.dtype), dtype_name(dtype));

            const ValueID out = declare_like(x, vx.shape, dtype, Lifetime::Activation, debug_name);
            graph_->add_node(Ops::K_CAST.id, {x}, {out});
            return out;
        }

        Status GraphBuilder::cast_into(const Traced& operand, ValueID destination) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID source, operand);

            const Value& vs = graph_->value(source);
            const Value& vd = graph_->value(destination);

            SA_REFUSE_IF(*this, vs.shape != vd.shape,
                         "CAST copies element for element, so its operands must have one shape; "
                         "got {} and {}", vs.shape.to_string(), vd.shape.to_string());
            SA_REFUSE_IF(*this, !is_real_float(vs.dtype) || !is_real_float(vd.dtype),
                         "CAST converts between the real floating types only (half, float32, "
                         "float64) and was asked for {} -> {}",
                         dtype_name(vs.dtype), dtype_name(vd.dtype));

            graph_->add_node(Ops::K_CAST.id, {source}, {destination});
            return Status();
        }

        Traced GraphBuilder::accumulate(const Traced& total, const Traced& contribution) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID acc, total);
            SA_TRY_ASSIGN(const ValueID delta, contribution);
            SA_TRY(observe(require_same(acc, delta, "ACCUMULATE")));

            const Value& v = graph_->value(acc);
            const ValueID out = declare_like(acc, v.shape, v.dtype, v.lifetime, "accumulated_grad");
            graph_->add_node(Ops::K_ACCUMULATE.id, {acc, delta}, {out});
            return out;
        }

        Traced GraphBuilder::layout_convert(const Traced& operand, TensorLayout layout) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& vx = graph_->value(x);
            SA_REFUSE_IF(*this, vx.shape.rank() != 4,
                         "LAYOUT_CONVERT needs a rank-4 operand; got {}", vx.shape.to_string());

            // Permute dimensions based on source operand layout and requested target layout.
            const bool to_nchw = vx.layout == TensorLayout::NHWC && layout == TensorLayout::NCHW;
            const bool to_nhwc = vx.layout == TensorLayout::NCHW && layout == TensorLayout::NHWC;
            const Shape converted = to_nchw
                ? Shape{vx.shape[0], vx.shape[3], vx.shape[1], vx.shape[2]}
                : to_nhwc
                    ? Shape{vx.shape[0], vx.shape[2], vx.shape[3], vx.shape[1]}
                    : vx.shape;

            const ValueID out = declare(converted, vx.dtype, Lifetime::Activation,
                                        "layout_convert");
            graph_->value(out).layout = layout;
            graph_->add_node(Ops::K_LAYOUT_CONVERT.id, {x}, {out});
            return out;
        }

        namespace
        {
            /** @brief Writes a ConvGeometry into CV-5's eight attribute slots. */
            Attributes geometry_attributes(const ConvGeometry& g) noexcept
            {
                Attributes a{};
                a.values[0] = static_cast<double>(g.kernel_h);
                a.values[1] = static_cast<double>(g.kernel_w);
                a.values[2] = static_cast<double>(g.stride_h);
                a.values[3] = static_cast<double>(g.stride_w);
                a.values[4] = static_cast<double>(g.dilation_h);
                a.values[5] = static_cast<double>(g.dilation_w);
                a.values[6] = static_cast<double>(g.pad_top);
                a.values[7] = static_cast<double>(g.pad_left);
                return a;
            }

            /**
             * @brief Writes convolution geometry and output extents into attribute slots.
             *
             * Preserves explicit window grid dimensions for lowering passes.
             */
            Attributes windowed_attributes(const ConvGeometry& g,
                                           int64_t out_h, int64_t out_w) noexcept
            {
                Attributes a = geometry_attributes(g);
                a.values[8] = static_cast<double>(out_h);
                a.values[9] = static_cast<double>(out_w);
                return a;
            }
        } // namespace

        Traced GraphBuilder::im2col(const Traced& operand, const ConvGeometry& g) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& in = graph_->value(x);
            SA_REFUSE_IF(*this, in.shape.rank() != 4,
                         "im2col needs a rank-4 [N,H,W,C] input; got rank {}", in.shape.rank());
            SA_TRY(observe(require_nhwc(in, "im2col")));

            // Default im2col assumes symmetric padding; asymmetric cases use im2col_with_extents.
            SA_TRY_ASSIGN(const SpatialExtents out,
                          observe(window_extents(in.shape[1], in.shape[2], g)));

            return im2col_with_extents(x, g, out.height, out.width);
        }

        Traced GraphBuilder::im2col_with_extents(const Traced& operand, const ConvGeometry& g,
                                                 int64_t out_h, int64_t out_w) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& in = graph_->value(x);
            SA_REFUSE_IF(*this, in.shape.rank() != 4,
                         "im2col needs a rank-4 [N,H,W,C] input; got rank {}", in.shape.rank());
            SA_TRY(observe(require_nhwc(in, "im2col")));
            SA_REFUSE_IF(*this, out_h <= 0 || out_w <= 0,
                         "im2col was given non-positive output extents {}x{}", out_h, out_w);

            const int64_t rows = in.shape[0] * out_h * out_w;
            const int64_t cols = g.kernel_h * g.kernel_w * in.shape[3];

            const ValueID out = declare_like(x, shape_of(rows, cols), in.dtype,
                                             Lifetime::Activation, "cols");
            graph_->add_node(Ops::K_IM2COL.id, {x}, {out}, windowed_attributes(g, out_h, out_w));
            return out;
        }

        Traced GraphBuilder::col2im(const Traced& cols, Shape image_shape,
                                    const ConvGeometry& g) const noexcept
        {
            SA_REFUSE_IF(*this, image_shape.rank() != 4,
                         "col2im returns a rank-4 [N,H,W,C] image; got rank {}",
                         image_shape.rank());

            // Default col2im assumes symmetric padding; backward passes use col2im_with_extents.
            SA_TRY_ASSIGN(const SpatialExtents out,
                          observe(window_extents(image_shape[1], image_shape[2], g)));

            return col2im_with_extents(cols, image_shape, g, out.height, out.width);
        }

        Traced GraphBuilder::col2im_with_extents(const Traced& operand, Shape image_shape,
                                                 const ConvGeometry& g,
                                                 int64_t out_h, int64_t out_w) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID cols, operand);

            const Value& c = graph_->value(cols);
            SA_REFUSE_IF(*this, image_shape.rank() != 4,
                         "col2im returns a rank-4 [N,H,W,C] image; got rank {}",
                         image_shape.rank());
            SA_REFUSE_IF(*this, c.shape.rank() != 2,
                         "col2im reads a rank-2 column matrix; got rank {}", c.shape.rank());
            SA_REFUSE_IF(*this, c.layout != TensorLayout::NHWC,
                         "col2im returns NHWC; this column matrix was produced from an "
                         "NCHW value. Cross with layout_convert first (CV-3).");

            const int64_t rows = image_shape[0] * out_h * out_w;
            const int64_t width = g.kernel_h * g.kernel_w * image_shape[3];

            SA_REFUSE_IF(*this, c.shape[0] != rows || c.shape[1] != width,
                         "col2im was given a [{}, {}] column matrix, but that geometry "
                         "over a [{}, {}, {}, {}] image implies [{}, {}].",
                         c.shape[0], c.shape[1], image_shape[0], image_shape[1],
                         image_shape[2], image_shape[3], rows, width);

            const ValueID out = declare_like(cols, image_shape, c.dtype,
                                             Lifetime::Activation, "image");
            graph_->add_node(Ops::K_COL2IM.id, {cols}, {out}, windowed_attributes(g, out_h, out_w));
            return out;
        }

        namespace
        {
            /** @brief Tells whether @p g is an unpadded 1x1 window of unit stride and dilation. */
            bool is_pointwise(const ConvGeometry& g) noexcept
            {
                return g.kernel_h == 1 && g.kernel_w == 1 && g.stride_h == 1 && g.stride_w == 1
                    && g.dilation_h == 1 && g.dilation_w == 1 && g.pad_top == 0 && g.pad_left == 0;
            }
        } // namespace

        Traced GraphBuilder::conv2d(const Traced& operand, const Traced& filters_in,
                                    const Traced& offsets, const ConvGeometry& g) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Shape image = graph_->value(x).shape;
            SA_REFUSE_IF(*this, image.rank() != 4,
                         "conv2d needs a rank-4 [N,H,W,C_in] input; got {}", image.to_string());
            SA_TRY_ASSIGN(const SpatialExtents out,
                          observe(window_extents(image[1], image[2], g)));

            return conv2d_with_extents(operand, filters_in, offsets, g, out.height, out.width);
        }

        Traced GraphBuilder::conv2d_with_extents(const Traced& operand, const Traced& filters_in,
                                                 const Traced& offsets, const ConvGeometry& g,
                                                 int64_t out_h, int64_t out_w) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);
            SA_TRY_ASSIGN(const ValueID weight, filters_in);
            SA_TRY_ASSIGN(const ValueID bias, offsets);

            // Shapes are held by value; each emitter below grows the table a reference points into.
            const Shape image = graph_->value(x).shape;
            const Shape filter = graph_->value(weight).shape;

            SA_REFUSE_IF(*this, image.rank() != 4,
                         "conv2d needs a rank-4 [N,H,W,C_in] input; got {}", image.to_string());
            SA_TRY(observe(require_nhwc(graph_->value(x), "conv2d")));
            SA_REFUSE_IF(*this, filter.rank() != 4,
                         "conv2d needs a rank-4 [C_out,kernel_h,kernel_w,C_in] weight; got {}",
                         filter.to_string());
            SA_REFUSE_IF(*this,
                         filter[1] != g.kernel_h || filter[2] != g.kernel_w
                             || filter[3] != image[3],
                         "conv2d with a {}x{} window over a {} input needs a [C_out, {}, {}, {}] "
                         "weight; got {}",
                         g.kernel_h, g.kernel_w, image.to_string(), g.kernel_h, g.kernel_w,
                         image[3], filter.to_string());

            if (bias != K_NO_VALUE)
            {
                const Shape& biases = graph_->value(bias).shape;
                SA_REFUSE_IF(*this, biases.rank() != 1 || biases[0] != filter[0],
                             "conv2d with {} filters needs a [{}] bias; got {}",
                             filter[0], filter[0], biases.to_string());
            }

            SA_REFUSE_IF(*this, out_h <= 0 || out_w <= 0,
                         "conv2d was given non-positive output extents {}x{}", out_h, out_w);

            // Row-major [C_out,R,S,C_in] flattens to (r * S + s) * C_in + c, IM2COL's column order.
            const int64_t taps = g.kernel_h * g.kernel_w * image[3];
            const Traced filters = reshape(weight, Shape({filter[0], taps}));

            const bool keeps_extents = out_h == image[1] && out_w == image[2];
            const Traced cols = is_pointwise(g) && keeps_extents
                ? reshape(x, Shape({image[0] * image[1] * image[2], image[3]}))
                : im2col_with_extents(x, g, out_h, out_w);

            const Traced product = matmul(cols, filters, false, true);
            const Traced rows = bias == K_NO_VALUE ? product : bias_add(product, bias);

            return reshape(rows, Shape({image[0], out_h, out_w, filter[0]}));
        }

        namespace
        {
            /** @brief Returns InvalidDescription unless @p taps is a [kernel_h, kernel_w, C] weight. */
            Status require_depthwise_taps(const Shape& taps, int64_t channels,
                                          const ConvGeometry& g, std::string_view what)
            {
                SA_FAIL_IF(taps.rank() != 3, StatusCode::InvalidDescription,
                           "{} needs a rank-3 [kernel_h, kernel_w, C] weight; got {}",
                           what, taps.to_string());
                SA_FAIL_IF(taps[0] != g.kernel_h || taps[1] != g.kernel_w || taps[2] != channels,
                           StatusCode::InvalidDescription,
                           "{} with a {}x{} window over {} channels needs a [{}, {}, {}] weight; "
                           "got {}",
                           what, g.kernel_h, g.kernel_w, channels, g.kernel_h, g.kernel_w,
                           channels, taps.to_string());
                return Status();
            }

            /** @brief Returns InvalidDescription unless @p a and @p b are one element type. */
            Status require_one_dtype(DType a, DType b, std::string_view what)
            {
                SA_FAIL_IF(a != b, StatusCode::InvalidDescription,
                           "{} needs operands of one element type; got {} and {}",
                           what, dtype_name(a), dtype_name(b));
                return Status();
            }

            /**
             * @brief Returns InvalidDescription unless @p grid is the [N,out_h,out_w,C] window
             *        grid over @p image.
             */
            Status require_window_grid(const Shape& grid, const Shape& image,
                                       const SpatialExtents& out, std::string_view what)
            {
                SA_FAIL_IF(grid.rank() != 4, StatusCode::InvalidDescription,
                           "{} needs a rank-4 [N,H,W,C] output gradient; got {}",
                           what, grid.to_string());
                SA_FAIL_IF(grid[0] != image[0] || grid[1] != out.height || grid[2] != out.width
                               || grid[3] != image[3],
                           StatusCode::InvalidDescription,
                           "{} was given an output gradient of {}, but a window over {} yields "
                           "[{}, {}, {}, {}]",
                           what, grid.to_string(), image.to_string(), image[0], out.height,
                           out.width, image[3]);
                return Status();
            }
        } // namespace

        Traced GraphBuilder::depthwise_conv2d(const Traced& operand, const Traced& taps,
                                              const ConvGeometry& g) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);
            SA_TRY_ASSIGN(const ValueID weight, taps);

            // Shapes are copied out: a declaration below grows the table a reference points into.
            const Shape image = graph_->value(x).shape;
            const DType dtype = graph_->value(x).dtype;

            SA_REFUSE_IF(*this, image.rank() != 4,
                         "depthwise_conv2d needs a rank-4 [N,H,W,C] input; got {}",
                         image.to_string());
            SA_TRY(observe(require_nhwc(graph_->value(x), "depthwise_conv2d")));
            SA_TRY(observe(require_depthwise_taps(graph_->value(weight).shape, image[3], g,
                                                  "depthwise_conv2d")));
            SA_TRY(observe(require_one_dtype(graph_->value(weight).dtype, dtype,
                                             "depthwise_conv2d")));

            SA_TRY_ASSIGN(const SpatialExtents out,
                          observe(window_extents(image[1], image[2], g)));

            const ValueID result = declare_like(
                x, Shape({image[0], out.height, out.width, image[3]}), dtype,
                Lifetime::Activation, "depthwise");
            graph_->add_node(Ops::K_DEPTHWISE_CONV2D.id, {x, weight}, {result},
                             geometry_attributes(g));
            return result;
        }

        Traced GraphBuilder::depthwise_conv2d_backward_input(const Traced& gradient,
                                                             const Traced& taps,
                                                             Shape input_shape,
                                                             const ConvGeometry& g) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID dy, gradient);
            SA_TRY_ASSIGN(const ValueID weight, taps);

            const Shape grad = graph_->value(dy).shape;
            const DType dtype = graph_->value(dy).dtype;

            SA_REFUSE_IF(*this, input_shape.rank() != 4,
                         "depthwise_conv2d_backward_input returns a rank-4 [N,H,W,C] input "
                         "gradient; got {}", input_shape.to_string());
            SA_TRY(observe(require_nhwc(graph_->value(dy), "depthwise_conv2d_backward_input")));
            SA_TRY(observe(require_depthwise_taps(graph_->value(weight).shape, input_shape[3], g,
                                                  "depthwise_conv2d_backward_input")));
            SA_TRY(observe(require_one_dtype(graph_->value(weight).dtype, dtype,
                                             "depthwise_conv2d_backward_input")));

            SA_TRY_ASSIGN(const SpatialExtents out,
                          observe(window_extents(input_shape[1], input_shape[2], g)));
            SA_TRY(observe(require_window_grid(grad, input_shape, out,
                                               "depthwise_conv2d_backward_input")));

            const ValueID result = declare_like(dy, input_shape, dtype, Lifetime::Activation, "dx");
            graph_->add_node(Ops::K_DEPTHWISE_CONV2D_BACKWARD_INPUT.id, {dy, weight}, {result},
                             geometry_attributes(g));
            return result;
        }

        Traced GraphBuilder::depthwise_conv2d_backward_weight(const Traced& gradient,
                                                              const Traced& forward,
                                                              const ConvGeometry& g) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID dy, gradient);
            SA_TRY_ASSIGN(const ValueID x, forward);

            const Shape image = graph_->value(x).shape;
            const Shape grad = graph_->value(dy).shape;
            const DType dtype = graph_->value(dy).dtype;

            SA_REFUSE_IF(*this, image.rank() != 4,
                         "depthwise_conv2d_backward_weight needs a rank-4 [N,H,W,C] input; got {}",
                         image.to_string());
            SA_TRY(observe(require_nhwc(graph_->value(x), "depthwise_conv2d_backward_weight")));
            SA_TRY(observe(require_nhwc(graph_->value(dy), "depthwise_conv2d_backward_weight")));
            SA_TRY(observe(require_one_dtype(graph_->value(x).dtype, dtype,
                                             "depthwise_conv2d_backward_weight")));

            SA_TRY_ASSIGN(const SpatialExtents out,
                          observe(window_extents(image[1], image[2], g)));
            SA_TRY(observe(require_window_grid(grad, image, out,
                                               "depthwise_conv2d_backward_weight")));

            const ValueID result = declare_like(dy, Shape({g.kernel_h, g.kernel_w, image[3]}),
                                                dtype, Lifetime::Activation, "dweight");
            graph_->add_node(Ops::K_DEPTHWISE_CONV2D_BACKWARD_WEIGHT.id, {dy, x}, {result},
                             geometry_attributes(g));
            return result;
        }

        Result<PoolResult> GraphBuilder::maxpool2d(const Traced& operand,
                                                   const ConvGeometry& g) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& in = graph_->value(x);
            SA_REFUSE_IF(*this, in.shape.rank() != 4,
                         "maxpool2d needs a rank-4 [N,H,W,C] input; got rank {}",
                         in.shape.rank());
            SA_TRY(observe(require_nhwc(in, "maxpool2d")));

            // Default maxpool2d assumes symmetric padding; asymmetric cases use with_extents.
            SA_TRY_ASSIGN(const SpatialExtents out,
                          observe(window_extents(in.shape[1], in.shape[2], g)));

            return maxpool2d_with_extents(x, g, out.height, out.width);
        }

        Result<PoolResult> GraphBuilder::maxpool2d_with_extents(const Traced& operand,
                                                                const ConvGeometry& g,
                                                                int64_t out_h, int64_t out_w) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& in = graph_->value(x);
            SA_REFUSE_IF(*this, in.shape.rank() != 4,
                         "maxpool2d needs a rank-4 [N,H,W,C] input; got rank {}",
                         in.shape.rank());
            SA_TRY(observe(require_nhwc(in, "maxpool2d")));
            SA_REFUSE_IF(*this, out_h <= 0 || out_w <= 0,
                         "maxpool2d was given non-positive output extents {}x{}",
                         out_h, out_w);

            const Shape pooled({in.shape[0], out_h, out_w, in.shape[3]});
            const DType dtype = in.dtype;
            const ValueID out = declare_like(x, pooled, dtype, Lifetime::Activation, "pooled");
            const ValueID idx = declare_like(x, pooled, DType::Int64, Lifetime::Activation,
                                             "argmax");

            graph_->add_node(Ops::K_MAXPOOL2D.id, {x}, {out, idx}, geometry_attributes(g));
            return PoolResult{out, idx};
        }

        Traced GraphBuilder::avgpool2d(const Traced& operand, const ConvGeometry& g) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& in = graph_->value(x);
            SA_REFUSE_IF(*this, in.shape.rank() != 4,
                         "avgpool2d needs a rank-4 [N,H,W,C] input; got rank {}",
                         in.shape.rank());
            SA_TRY(observe(require_nhwc(in, "avgpool2d")));

            SA_TRY_ASSIGN(const SpatialExtents pooled,
                          observe(window_extents(in.shape[1], in.shape[2], g)));

            return avgpool2d_with_extents(x, g, pooled.height, pooled.width);
        }

        Traced GraphBuilder::avgpool2d_with_extents(const Traced& operand, const ConvGeometry& g,
                                                    int64_t out_h, int64_t out_w) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& in = graph_->value(x);
            SA_REFUSE_IF(*this, in.shape.rank() != 4,
                         "avgpool2d needs a rank-4 [N,H,W,C] input; got rank {}",
                         in.shape.rank());
            SA_TRY(observe(require_nhwc(in, "avgpool2d")));
            SA_REFUSE_IF(*this, out_h <= 0 || out_w <= 0,
                         "avgpool2d was given non-positive output extents {}x{}", out_h, out_w);

            const Shape pooled({in.shape[0], out_h, out_w, in.shape[3]});
            const DType dtype = in.dtype;
            const ValueID out = declare_like(x, pooled, dtype, Lifetime::Activation, "pooled");
            graph_->add_node(Ops::K_AVGPOOL2D.id, {x}, {out}, geometry_attributes(g));
            return out;
        }

        Traced GraphBuilder::upsample2d(const Traced& operand, int64_t scale_h,
                                        int64_t scale_w) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& in = graph_->value(x);
            SA_REFUSE_IF(*this, in.shape.rank() != 4,
                         "upsample2d needs a rank-4 [N,H,W,C] input; got rank {}",
                         in.shape.rank());
            SA_TRY(observe(require_nhwc(in, "upsample2d")));

            SA_TRY_ASSIGN(const SpatialExtents scaled,
                          observe(upsampled_extents(in.shape[1], in.shape[2], scale_h, scale_w)));

            const ValueID out = declare_like(
                x, Shape({in.shape[0], scaled.height, scaled.width, in.shape[3]}),
                in.dtype, Lifetime::Activation, "upsampled");

            Attributes a{};
            a.values[0] = static_cast<double>(scale_h);
            a.values[1] = static_cast<double>(scale_w);
            graph_->add_node(Ops::K_UPSAMPLE2D.id, {x}, {out}, a);
            return out;
        }

        Traced GraphBuilder::upsample2d_bilinear(const Traced& operand, int64_t scale_h,
                                                 int64_t scale_w) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& in = graph_->value(x);
            SA_REFUSE_IF(*this, in.shape.rank() != 4,
                         "upsample2d_bilinear needs a rank-4 [N,H,W,C] input; got rank {}",
                         in.shape.rank());
            SA_REFUSE_IF(*this, !is_real_float(in.dtype),
                         "upsample2d_bilinear needs a half, float32 or float64 input; got {}",
                         dtype_name(in.dtype));
            SA_TRY(observe(require_nhwc(in, "upsample2d_bilinear")));

            SA_TRY_ASSIGN(const SpatialExtents scaled,
                          observe(upsampled_extents(in.shape[1], in.shape[2], scale_h, scale_w)));

            const ValueID out = declare_like(
                x, Shape({in.shape[0], scaled.height, scaled.width, in.shape[3]}),
                in.dtype, Lifetime::Activation, "upsampled");

            Attributes a{};
            a.values[0] = static_cast<double>(scale_h);
            a.values[1] = static_cast<double>(scale_w);
            graph_->add_node(Ops::K_UPSAMPLE2D_BILINEAR.id, {x}, {out}, a);
            return out;
        }

        Traced GraphBuilder::spatial_mean(const Traced& operand) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& in = graph_->value(x);
            SA_REFUSE_IF(*this, in.shape.rank() != 4,
                         "spatial_mean needs a rank-4 [N,H,W,C] input; got rank {}",
                         in.shape.rank());
            SA_REFUSE_IF(*this, in.layout != TensorLayout::NHWC,
                         "spatial_mean reads NHWC; this value is NCHW. Cross with "
                         "layout_convert first (CV-3).");

            const ValueID out = declare_like(x, Shape({in.shape[0], in.shape[3]}), in.dtype,
                                             Lifetime::Activation, "spatial_mean");
            graph_->add_node(Ops::K_SPATIAL_MEAN.id, {x}, {out});
            return out;
        }

        Traced GraphBuilder::maxpool2d_backward(const Traced& gradient, const Traced& argmax,
                                                Shape input_shape, const ConvGeometry& g) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID dy, gradient);
            SA_TRY_ASSIGN(const ValueID indices, argmax);

            const Value& gy = graph_->value(dy);
            SA_REFUSE_IF(*this, gy.shape.rank() != 4,
                         "maxpool2d_backward needs a rank-4 [N,H,W,C] output gradient; got "
                         "rank {}", gy.shape.rank());
            SA_REFUSE_IF(*this, gy.layout != TensorLayout::NHWC,
                         "maxpool2d_backward reads NHWC; this value is NCHW. Cross with "
                         "layout_convert first (CV-3).");
            SA_REFUSE_IF(*this, input_shape.rank() != 4,
                         "maxpool2d_backward returns a rank-4 [N,H,W,C] input gradient; got "
                         "rank {}", input_shape.rank());

            const Value& ix = graph_->value(indices);
            SA_REFUSE_IF(*this, ix.dtype != DType::Int64,
                         "maxpool2d_backward's indices must be INT64; got {}",
                         dtype_name(ix.dtype));
            SA_REFUSE_IF(*this, ix.shape != gy.shape,
                         "maxpool2d_backward's indices must share its output gradient's shape");

            const ValueID out = declare_like(dy, input_shape, gy.dtype,
                                             Lifetime::Activation, "dx");
            graph_->add_node(Ops::K_MAXPOOL2D_BACKWARD.id, {dy, indices}, {out},
                             geometry_attributes(g));
            return out;
        }

        Traced GraphBuilder::avgpool2d_backward(const Traced& gradient, Shape input_shape,
                                                const ConvGeometry& g) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID dy, gradient);

            const Value& gy = graph_->value(dy);
            SA_REFUSE_IF(*this, gy.shape.rank() != 4,
                         "avgpool2d_backward needs a rank-4 [N,H,W,C] output gradient; got "
                         "rank {}", gy.shape.rank());
            SA_REFUSE_IF(*this, gy.layout != TensorLayout::NHWC,
                         "avgpool2d_backward reads NHWC; this value is NCHW. Cross with "
                         "layout_convert first (CV-3).");
            SA_REFUSE_IF(*this, input_shape.rank() != 4,
                         "avgpool2d_backward returns a rank-4 [N,H,W,C] input gradient; got "
                         "rank {}", input_shape.rank());

            const ValueID out = declare_like(dy, input_shape, gy.dtype,
                                             Lifetime::Activation, "dx");
            graph_->add_node(Ops::K_AVGPOOL2D_BACKWARD.id, {dy}, {out}, geometry_attributes(g));
            return out;
        }

        Traced GraphBuilder::upsample2d_backward(const Traced& gradient, Shape input_shape,
                                                 int64_t scale_h, int64_t scale_w) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID dy, gradient);

            const Value& gy = graph_->value(dy);
            SA_REFUSE_IF(*this, gy.shape.rank() != 4,
                         "upsample2d_backward needs a rank-4 [N,H,W,C] output gradient; got "
                         "rank {}", gy.shape.rank());
            SA_REFUSE_IF(*this, gy.layout != TensorLayout::NHWC,
                         "upsample2d_backward reads NHWC; this value is NCHW. Cross with "
                         "layout_convert first (CV-3).");
            SA_REFUSE_IF(*this, input_shape.rank() != 4,
                         "upsample2d_backward returns a rank-4 [N,H,W,C] input gradient; got "
                         "rank {}", input_shape.rank());
            SA_TRY(observe(require_upsample_scales("upsample2d_backward", scale_h, scale_w)));

            const ValueID out = declare_like(dy, input_shape, gy.dtype,
                                             Lifetime::Activation, "dx");

            Attributes a{};
            a.values[0] = static_cast<double>(scale_h);
            a.values[1] = static_cast<double>(scale_w);
            graph_->add_node(Ops::K_UPSAMPLE2D_BACKWARD.id, {dy}, {out}, a);
            return out;
        }

        Traced GraphBuilder::upsample2d_bilinear_backward(const Traced& gradient,
                                                          Shape input_shape, int64_t scale_h,
                                                          int64_t scale_w) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID dy, gradient);

            const Value& gy = graph_->value(dy);
            SA_REFUSE_IF(*this, gy.shape.rank() != 4,
                         "upsample2d_bilinear_backward needs a rank-4 [N,H,W,C] output gradient; "
                         "got rank {}", gy.shape.rank());
            SA_REFUSE_IF(*this, gy.layout != TensorLayout::NHWC,
                         "upsample2d_bilinear_backward reads NHWC; this value is NCHW. Cross "
                         "with layout_convert first (CV-3).");
            SA_REFUSE_IF(*this, input_shape.rank() != 4,
                         "upsample2d_bilinear_backward returns a rank-4 [N,H,W,C] input "
                         "gradient; got rank {}", input_shape.rank());
            SA_TRY(observe(require_upsample_scales("upsample2d_bilinear_backward", scale_h,
                                                   scale_w)));

            const ValueID out = declare_like(dy, input_shape, gy.dtype,
                                             Lifetime::Activation, "dx");

            Attributes a{};
            a.values[0] = static_cast<double>(scale_h);
            a.values[1] = static_cast<double>(scale_w);
            graph_->add_node(Ops::K_UPSAMPLE2D_BILINEAR_BACKWARD.id, {dy}, {out}, a);
            return out;
        }

        Traced GraphBuilder::spatial_mean_backward(const Traced& gradient,
                                                   Shape input_shape) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID dy, gradient);

            const Value& gy = graph_->value(dy);
            SA_REFUSE_IF(*this, gy.shape.rank() != 2,
                         "spatial_mean_backward needs a rank-2 [N,C] output gradient; got "
                         "rank {}", gy.shape.rank());
            SA_REFUSE_IF(*this, gy.layout != TensorLayout::NHWC,
                         "spatial_mean_backward reads NHWC; this value is NCHW. Cross with "
                         "layout_convert first (CV-3).");
            SA_REFUSE_IF(*this, input_shape.rank() != 4,
                         "spatial_mean_backward returns a rank-4 [N,H,W,C] input gradient; got "
                         "rank {}", input_shape.rank());

            const ValueID out = declare_like(dy, input_shape, gy.dtype,
                                             Lifetime::Activation, "dx");
            graph_->add_node(Ops::K_SPATIAL_MEAN_BACKWARD.id, {dy}, {out});
            return out;
        }

        Traced GraphBuilder::concat_channels(SushiRuntime::span<const ValueID> parts) const noexcept
        {
            SA_REFUSE_IF(*this, parts.empty(), "concat_channels needs at least one operand");

            const Value& first = graph_->value(parts[0]);
            SA_REFUSE_IF(*this, first.shape.rank() != 4,
                         "concat_channels needs rank-4 operands; got rank {}",
                         first.shape.rank());
            SA_REFUSE_IF(*this, first.layout != TensorLayout::NHWC,
                         "concat_channels reads NHWC; this value is NCHW. Cross with "
                         "layout_convert first (CV-3).");

            int64_t channels = 0;
            for (std::size_t i = 0; i < parts.size(); ++i)
            {
                const Value& p = graph_->value(parts[i]);
                SA_REFUSE_IF(*this, p.shape.rank() != 4,
                             "concat_channels needs rank-4 operands; got rank {}",
                             p.shape.rank());
                SA_REFUSE_IF(*this, p.layout != TensorLayout::NHWC,
                             "concat_channels reads NHWC; this value is NCHW. Cross with "
                             "layout_convert first (CV-3).");
                SA_REFUSE_IF(*this, p.shape[0] != first.shape[0] || p.shape[1] != first.shape[1]
                                        || p.shape[2] != first.shape[2],
                             "concat_channels operands must agree on N, H and W; "
                             "got [{}, {}, {}, *] against [{}, {}, {}, *].",
                             p.shape[0], p.shape[1], p.shape[2],
                             first.shape[0], first.shape[1], first.shape[2]);
                SA_REFUSE_IF(*this, p.dtype != first.dtype,
                             "concat_channels operands must share a dtype");
                channels += p.shape[3];
            }

            const ValueID out = declare_like(
                parts[0], Shape({first.shape[0], first.shape[1], first.shape[2], channels}),
                first.dtype, Lifetime::Activation, "concat");

            graph_->add_node(Ops::K_CONCAT_CHANNELS.id,
                             std::vector<ValueID>(parts.begin(), parts.end()), {out});
            return out;
        }

        Traced GraphBuilder::slice_channels(const Traced& operand, int64_t offset,
                                            int64_t count) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& in = graph_->value(x);
            SA_REFUSE_IF(*this, in.shape.rank() != 4,
                         "slice_channels needs a rank-4 input; got rank {}", in.shape.rank());
            SA_REFUSE_IF(*this, in.layout != TensorLayout::NHWC,
                         "slice_channels reads NHWC; this value is NCHW. Cross with "
                         "layout_convert first (CV-3).");
            SA_REFUSE_IF(*this, offset < 0 || count <= 0 || offset + count > in.shape[3],
                         "slice_channels [{}, {}) does not fit {} channels",
                         offset, offset + count, in.shape[3]);

            const ValueID out = declare_like(
                x, Shape({in.shape[0], in.shape[1], in.shape[2], count}),
                in.dtype, Lifetime::Activation, "slice");

            Attributes a{};
            a.values[0] = static_cast<double>(offset);
            graph_->add_node(Ops::K_SLICE_CHANNELS.id, {x}, {out}, a);
            return out;
        }

        Traced GraphBuilder::channel_affine(const Traced& operand, const Traced& scale_in,
                                            const Traced& shift_in) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);
            SA_TRY_ASSIGN(const ValueID gamma, scale_in);
            SA_TRY_ASSIGN(const ValueID beta, shift_in);

            const Value& in = graph_->value(x);
            SA_REFUSE_IF(*this, in.shape.rank() != 4,
                         "channel_affine needs a rank-4 input; got rank {}", in.shape.rank());
            SA_REFUSE_IF(*this, in.layout != TensorLayout::NHWC,
                         "channel_affine reads NHWC; this value is NCHW. Cross with "
                         "layout_convert first (CV-3).");

            for (ValueID p : {gamma, beta})
            {
                const Value& v = graph_->value(p);
                SA_REFUSE_IF(*this, v.shape.rank() != 1 || v.shape[0] != in.shape[3],
                             "channel_affine's per-channel parameters must be [{}]; got a "
                             "rank-{} value", in.shape[3], v.shape.rank());
            }

            const ValueID out = declare_like(x, in.shape, in.dtype, Lifetime::Activation,
                                             "affine");
            graph_->add_node(Ops::K_CHANNEL_AFFINE.id, {x, gamma, beta}, {out});
            return out;
        }

        Traced GraphBuilder::sum_channels(const Traced& operand) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& in = graph_->value(x);
            SA_REFUSE_IF(*this, in.shape.rank() != 4,
                         "sum_channels needs a rank-4 input; got rank {}", in.shape.rank());
            SA_REFUSE_IF(*this, in.layout != TensorLayout::NHWC,
                         "sum_channels reads NHWC; this value is NCHW. Cross with "
                         "layout_convert first (CV-3).");

            // In NHWC layout, channel sums reduce across rows of a reshaped matrix.
            const int64_t rows = in.shape[0] * in.shape[1] * in.shape[2];
            return sum_rows(reshape(x, Shape({rows, in.shape[3]})));
        }

        Result<BatchNormResult> GraphBuilder::batchnorm2d(const Traced& operand,
                                                          const Traced& scale_in,
                                                          const Traced& shift_in,
                                                          double epsilon) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);
            SA_TRY_ASSIGN(const ValueID gamma, scale_in);
            SA_TRY_ASSIGN(const ValueID beta, shift_in);

            const Value& in = graph_->value(x);
            SA_REFUSE_IF(*this, in.shape.rank() != 4,
                         "batchnorm2d needs a rank-4 [N,H,W,C] input; got rank {}",
                         in.shape.rank());
            SA_REFUSE_IF(*this, in.layout != TensorLayout::NHWC,
                         "batchnorm2d reads NHWC; this value is NCHW. Cross with "
                         "layout_convert first (CV-3).");
            SA_REFUSE_IF(*this, epsilon <= 0.0,
                         "batchnorm2d's epsilon must be positive; got {}", epsilon);

            for (ValueID p : {gamma, beta})
            {
                const Value& v = graph_->value(p);
                SA_REFUSE_IF(*this, v.shape.rank() != 1 || v.shape[0] != in.shape[3],
                             "batchnorm2d's per-channel parameters must be [{}]; got a "
                             "rank-{} value", in.shape[3], v.shape.rank());
                SA_REFUSE_IF(*this, v.dtype != in.dtype,
                             "batchnorm2d's per-channel parameters must share the input's "
                             "element type; got {} against {}",
                             dtype_name(v.dtype), dtype_name(in.dtype));
            }

            // A declaration grows the value table, so the shape and the type are held by value.
            const Shape image = in.shape;
            const DType dtype = in.dtype;
            const Shape per_channel({image[3]});

            const ValueID y = declare_like(x, image, dtype, Lifetime::Activation, "bn");

            // Normalization statistics are preserved directly to avoid numerical drift.
            const ValueID mean = declare_like(x, per_channel, dtype, Lifetime::Activation,
                                              "bn_saved_mean");
            const ValueID inv_std = declare_like(x, per_channel, dtype, Lifetime::Activation,
                                                 "bn_saved_inv_std");
            const ValueID variance = declare_like(x, per_channel, dtype, Lifetime::Activation,
                                                  "bn_batch_variance");

            Attributes a{};
            a.values[0] = epsilon;
            graph_->add_node(Ops::K_BATCHNORM2D.id, {x, gamma, beta}, {y, mean, inv_std, variance},
                             a);
            return BatchNormResult{y, mean, inv_std, variance};
        }

        Result<BatchNormGrads> GraphBuilder::batchnorm2d_backward(
            const Traced& gradient, const Traced& forward, const Traced& scale_in,
            const Traced& mean_in, const Traced& inv_std_in) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID dy, gradient);
            SA_TRY_ASSIGN(const ValueID x, forward);
            SA_TRY_ASSIGN(const ValueID gamma, scale_in);
            SA_TRY_ASSIGN(const ValueID saved_mean, mean_in);
            SA_TRY_ASSIGN(const ValueID saved_inv_std, inv_std_in);

            const Value& gy = graph_->value(dy);
            SA_REFUSE_IF(*this, gy.shape.rank() != 4,
                         "batchnorm2d_backward needs a rank-4 [N,H,W,C] output gradient; got "
                         "rank {}", gy.shape.rank());
            SA_REFUSE_IF(*this, gy.layout != TensorLayout::NHWC,
                         "batchnorm2d_backward reads NHWC; this value is NCHW. Cross with "
                         "layout_convert first (CV-3).");

            const Value& in = graph_->value(x);
            SA_REFUSE_IF(*this, in.shape.rank() != 4,
                         "batchnorm2d_backward needs a rank-4 [N,H,W,C] input; got rank {}",
                         in.shape.rank());
            SA_REFUSE_IF(*this, in.layout != TensorLayout::NHWC,
                         "batchnorm2d_backward reads NHWC; this value is NCHW. Cross with "
                         "layout_convert first (CV-3).");
            SA_TRY(observe(require_same(dy, x, "batchnorm2d_backward")));

            for (ValueID p : {gamma, saved_mean, saved_inv_std})
            {
                const Value& v = graph_->value(p);
                SA_REFUSE_IF(*this, v.shape.rank() != 1 || v.shape[0] != in.shape[3],
                             "batchnorm2d_backward's per-channel operands must be [{}]; got a "
                             "rank-{} value", in.shape[3], v.shape.rank());
            }

            // A declaration grows the value table, so the shape and the type are held by value.
            const Shape image = in.shape;
            const DType dtype = in.dtype;
            const Shape per_channel({image[3]});
            const ValueID dx = declare_like(x, image, dtype, Lifetime::Activation, "bn_dx");
            const ValueID dgamma = declare_like(x, per_channel, dtype, Lifetime::Activation,
                                                "bn_dgamma");
            const ValueID dbeta = declare_like(x, per_channel, dtype, Lifetime::Activation,
                                               "bn_dbeta");

            graph_->add_node(Ops::K_BATCHNORM2D_BACKWARD.id,
                             {dy, x, gamma, saved_mean, saved_inv_std},
                             {dx, dgamma, dbeta});
            return BatchNormGrads{dx, dgamma, dbeta};
        }

        Result<BatchNormFold> GraphBuilder::batchnorm_fold(const Traced& scale_in,
                                                           const Traced& shift_in,
                                                           const Traced& mean_in,
                                                           const Traced& variance_in,
                                                           double epsilon) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID gamma, scale_in);
            SA_TRY_ASSIGN(const ValueID beta, shift_in);
            SA_TRY_ASSIGN(const ValueID mean, mean_in);
            SA_TRY_ASSIGN(const ValueID variance, variance_in);

            // A declaration grows the value table, so gamma's description is held by value.
            const Shape per_channel = graph_->value(gamma).shape;
            const DType dtype = graph_->value(gamma).dtype;
            const TensorLayout layout = graph_->value(gamma).layout;

            SA_REFUSE_IF(*this, per_channel.rank() != 1,
                         "batchnorm_fold needs a rank-1 [C] gamma; got {}",
                         per_channel.to_string());
            SA_REFUSE_IF(*this, !is_real_float(dtype),
                         "batchnorm_fold needs a half, float32 or float64 gamma; got {}",
                         dtype_name(dtype));
            SA_REFUSE_IF(*this, epsilon <= 0.0,
                         "batchnorm_fold's epsilon must be positive; got {}", epsilon);

            const std::pair<ValueID, std::string_view> others[] = {
                {beta, "beta"}, {mean, "mean"}, {variance, "variance"}};

            for (const std::pair<ValueID, std::string_view>& other : others)
            {
                const Value& v = graph_->value(other.first);
                SA_REFUSE_IF(*this, v.shape != per_channel,
                             "batchnorm_fold needs its {} shaped like gamma, {}; got {}",
                             other.second, per_channel.to_string(), v.shape.to_string());
                SA_REFUSE_IF(*this, v.dtype != dtype,
                             "batchnorm_fold needs its {} in gamma's element type, {}; got {}",
                             other.second, dtype_name(dtype), dtype_name(v.dtype));
                SA_REFUSE_IF(*this, v.layout != layout,
                             "batchnorm_fold needs its {} in gamma's layout; cross with "
                             "layout_convert first (CV-3).",
                             other.second);
            }

            const ValueID scale = declare_like(gamma, per_channel, dtype, Lifetime::Activation,
                                               "bn_fold_scale");
            const ValueID shift = declare_like(gamma, per_channel, dtype, Lifetime::Activation,
                                               "bn_fold_shift");

            Attributes a{};
            a.values[0] = epsilon;
            graph_->add_node(Ops::K_BATCHNORM_FOLD.id, {gamma, beta, mean, variance},
                             {scale, shift}, a);
            return BatchNormFold{scale, shift};
        }

        Result<LayerNormResult> GraphBuilder::layer_norm(const Traced& operand,
                                                         const Traced& gain,
                                                         const Traced& offset,
                                                         double epsilon) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);
            SA_TRY_ASSIGN(const ValueID gamma, gain);
            SA_TRY_ASSIGN(const ValueID beta, offset);

            // The description is copied; declaring a result grows the value table.
            const Shape shape = graph_->value(x).shape;
            const DType dtype = graph_->value(x).dtype;

            SA_REFUSE_IF(*this, shape.rank() < 1 || shape.num_elements() < 1,
                         "layer_norm needs a [..., D] input with an element; got {}",
                         shape.to_string());
            SA_REFUSE_IF(*this, !is_real_float(dtype),
                         "layer_norm needs a half, float32 or float64 input; got {}",
                         dtype_name(dtype));
            SA_REFUSE_IF(*this, !(epsilon > 0.0),
                         "layer_norm's epsilon must be positive; got {}", epsilon);

            const int64_t width = shape[shape.rank() - 1];
            const std::pair<ValueID, std::string_view> parameters[] = {{gamma, "gamma"},
                                                                       {beta, "beta"}};
            for (const std::pair<ValueID, std::string_view>& parameter : parameters)
            {
                const Value& v = graph_->value(parameter.first);
                SA_REFUSE_IF(*this, v.shape != shape_of(width) || v.dtype != dtype,
                             "layer_norm needs its {} as [{}] of {}; got {} of {}",
                             parameter.second, width, dtype_name(dtype), v.shape.to_string(),
                             dtype_name(v.dtype));
            }

            const Shape per_row = shape_of(shape.num_elements() / width);
            const ValueID y = declare_like(x, shape, dtype, Lifetime::Activation, "ln");
            const ValueID mean = declare_like(x, per_row, dtype, Lifetime::Activation,
                                              "ln_saved_mean");
            const ValueID inv_std = declare_like(x, per_row, dtype, Lifetime::Activation,
                                                 "ln_saved_inv_std");

            Attributes attributes{};
            attributes.values[0] = epsilon;
            graph_->add_node(Ops::K_LAYER_NORM.id, {x, gamma, beta}, {y, mean, inv_std},
                             attributes);
            return LayerNormResult{y, mean, inv_std};
        }

        Result<LayerNormGrads> GraphBuilder::layer_norm_backward(
            const Traced& gradient, const Traced& forward, const Traced& gain,
            const Traced& mean_in, const Traced& inv_std_in) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID dy, gradient);
            SA_TRY_ASSIGN(const ValueID x, forward);
            SA_TRY_ASSIGN(const ValueID gamma, gain);
            SA_TRY_ASSIGN(const ValueID saved_mean, mean_in);
            SA_TRY_ASSIGN(const ValueID saved_inv_std, inv_std_in);

            // The description is copied; declaring a result grows the value table.
            const Shape shape = graph_->value(x).shape;
            const DType dtype = graph_->value(x).dtype;

            SA_REFUSE_IF(*this, shape.rank() < 1 || shape.num_elements() < 1,
                         "layer_norm_backward needs a [..., D] input with an element; got {}",
                         shape.to_string());
            SA_REFUSE_IF(*this, !is_real_float(dtype),
                         "layer_norm_backward needs a half, float32 or float64 input; got {}",
                         dtype_name(dtype));

            const int64_t width = shape[shape.rank() - 1];
            const Shape per_row = shape_of(shape.num_elements() / width);
            const std::pair<ValueID, Shape> operands[] = {{dy, shape},
                                                          {gamma, shape_of(width)},
                                                          {saved_mean, per_row},
                                                          {saved_inv_std, per_row}};
            for (const std::pair<ValueID, Shape>& operand : operands)
            {
                const Value& v = graph_->value(operand.first);
                SA_REFUSE_IF(*this, v.shape != operand.second || v.dtype != dtype,
                             "layer_norm_backward over an input of {} needs an operand of {} "
                             "in {}; got {} in {}",
                             shape.to_string(), operand.second.to_string(), dtype_name(dtype),
                             v.shape.to_string(), dtype_name(v.dtype));
            }

            const ValueID dx = declare_like(x, shape, dtype, Lifetime::Activation, "ln_dx");
            const ValueID dgamma = declare_like(x, shape_of(width), dtype, Lifetime::Activation,
                                                "ln_dgamma");
            const ValueID dbeta = declare_like(x, shape_of(width), dtype, Lifetime::Activation,
                                               "ln_dbeta");

            graph_->add_node(Ops::K_LAYER_NORM_BACKWARD.id,
                             {dy, x, gamma, saved_mean, saved_inv_std}, {dx, dgamma, dbeta});
            return LayerNormGrads{dx, dgamma, dbeta};
        }

        std::uint64_t dropout_seed(const Attributes& attributes) noexcept
        {
            const std::uint64_t high =
                static_cast<std::uint64_t>(attributes.get(K_DROPOUT_SEED_HIGH_SLOT));
            const std::uint64_t low =
                static_cast<std::uint64_t>(attributes.get(K_DROPOUT_SEED_LOW_SLOT));
            return (high << K_SEED_HALF_BITS) | low;
        }

        Result<DropoutResult> GraphBuilder::dropout(const Traced& operand, double rate,
                                                    std::uint64_t seed) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            // The description is copied; declaring a result grows the value table.
            const Shape shape = graph_->value(x).shape;
            const DType dtype = graph_->value(x).dtype;

            SA_REFUSE_IF(*this, shape.num_elements() < 1,
                         "dropout needs an input with an element; got {}", shape.to_string());
            SA_REFUSE_IF(*this, !is_real_float(dtype),
                         "dropout needs a half, float32 or float64 input; got {}",
                         dtype_name(dtype));
            SA_REFUSE_IF(*this, !(rate > 0.0 && rate < 1.0),
                         "dropout needs a rate in (0, 1); got {}", rate);

            const ValueID y = declare_like(x, shape, dtype, Lifetime::Activation, "dropout");
            const ValueID mask = declare_like(x, shape, dtype, Lifetime::Activation,
                                              "dropout_saved_mask");

            // A double holds 32 bits exactly, so the seed travels as its two halves.
            Attributes attributes{};
            attributes.values[K_DROPOUT_RATE_SLOT] = rate;
            attributes.values[K_DROPOUT_SEED_HIGH_SLOT] =
                static_cast<double>(seed >> K_SEED_HALF_BITS);
            attributes.values[K_DROPOUT_SEED_LOW_SLOT] =
                static_cast<double>(seed & K_SEED_HALF_MASK);
            graph_->add_node(Ops::K_DROPOUT.id, {x}, {y, mask}, attributes);
            return DropoutResult{y, mask};
        }

        Traced GraphBuilder::reshape(const Traced& operand, Shape shape) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            const Value& in = graph_->value(x);
            SA_REFUSE_IF(*this, in.shape.num_elements() != shape.num_elements(),
                         "reshape moves no data, so it cannot change the element count: "
                         "{} elements cannot be seen as {}.",
                         in.shape.num_elements(), shape.num_elements());

            const ValueID out = declare_like(x, shape, in.dtype, Lifetime::Activation, "reshape");
            graph_->add_node(Ops::K_RESHAPE.id, {x}, {out});
            return out;
        }

        Traced GraphBuilder::transpose(const Traced& operand,
                                       SushiRuntime::span<const int64_t> permutation) const noexcept
        {
            SA_TRY_ASSIGN(const ValueID x, operand);

            // The description is copied; declaring the result grows the value table.
            const Shape shape = graph_->value(x).shape;
            const DType dtype = graph_->value(x).dtype;
            const int32_t rank = shape.rank();

            SA_REFUSE_IF(*this, rank < 2,
                         "transpose needs a batch axis and one more; got {}", shape.to_string());
            SA_REFUSE_IF(*this, !is_real_float(dtype),
                         "transpose needs a half, float32 or float64 value; got {}",
                         dtype_name(dtype));
            SA_REFUSE_IF(*this, permutation.size() != static_cast<std::size_t>(rank - 1)
                                    || !is_axis_permutation(permutation),
                         "transpose of {} needs a permutation of its {} per-sample axes; got {} "
                         "entries",
                         shape.to_string(), rank - 1, permutation.size());
            SA_REFUSE_IF(*this, !plan_permuted_copy(shape, permutation).fits,
                         "transpose of {} moves more than {} runs of axes, which one copy cannot "
                         "walk",
                         shape.to_string(), K_COPY_AXES);

            std::array<int64_t, K_MAX_RANK> dims{};
            dims[0] = shape[0];
            Attributes attributes{};
            for (std::size_t axis = 0; axis < permutation.size(); ++axis)
            {
                dims[axis + 1] = shape[static_cast<int32_t>(permutation[axis]) + 1];
                attributes.values[axis] = static_cast<double>(permutation[axis]);
            }

            const Shape permuted(
                SushiRuntime::span<const int64_t>(dims.data(), static_cast<std::size_t>(rank)));
            const ValueID out = declare_like(x, permuted, dtype, Lifetime::Activation,
                                             "transpose");
            graph_->add_node(Ops::K_TRANSPOSE.id, {x}, {out}, attributes);
            return out;
        }

        Traced GraphBuilder::stop_gradient(const Traced& x) const noexcept
        {
            return unary(Ops::K_STOP_GRADIENT.id, x);
        }

    } // namespace Graph
} // namespace SushiAI
