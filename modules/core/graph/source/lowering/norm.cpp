/**************************************************************************/
/* norm.cpp                                                               */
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
 * @file norm.cpp
 * @brief Implements the lowering rows of the normalization operations.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/lowering/norm.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <SushiRuntime/core/determinism.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiBLAS/arithmetic/safe_math.hpp>
#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/broadcast/dispatch.hpp>
#include <SushiBLAS/engine/operation_options.hpp>
#include <SushiBLAS/functor_map/read_binding.hpp>
#include <SushiBLAS/functor_map/scalar_binding.hpp>
#include <SushiBLAS/functor_map/write_binding.hpp>
#include <SushiBLAS/elementwise/elementwise.hpp>
#include <SushiBLAS/index/index_ops.hpp>
#include <SushiBLAS/random/random.hpp>
#include <SushiBLAS/reductions/centred_reduction.hpp>
#include <SushiBLAS/reductions/dispatch.hpp>
#include <SushiBLAS/reductions/reductions.hpp>
#include <SushiBLAS/spatial/spatial.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/graph/lowering/context.hpp>
#include <SushiAI/ops/ops.hpp>

namespace SushiAI
{
    namespace Graph
    {
        namespace
        {
            /**
             * @brief Returns a rank-2 `[N*H*W, C]` view over the storage of an NHWC tensor.
             * @param t The NHWC tensor; must be contiguous.
             * @param rows The product of the batch and the two spatial extents.
             * @param cols The channel count.
             */
            SushiBLAS::Tensor channel_rows(const SushiBLAS::Tensor& t, int64_t rows, int64_t cols)
            {
                const int64_t extents[2] = {rows, cols};
                return SushiBLAS::Tensor(
                    t.storage, SushiRuntime::span<const int64_t>(extents, 2),
                    t.dtype, t.storage_offset, t.layout);
            }

            /**
             * @brief Returns a rank-4 `[rows, 1, 1, cols]` view whose channel axis is a column.
             * @param t A contiguous tensor of rows * cols elements.
             */
            SushiBLAS::Tensor column_channels(const SushiBLAS::Tensor& t, int64_t rows,
                                              int64_t cols)
            {
                const int64_t extents[4] = {rows, 1, 1, cols};
                return SushiBLAS::Tensor(
                    t.storage, SushiRuntime::span<const int64_t>(extents, 4),
                    t.dtype, t.storage_offset, t.layout);
            }

            /**
             * @brief Returns a strided rank-4 `[1, 1, cols, rows]` view whose channel axis is a
             *        row, so a per-channel kernel broadcasts one value over each row.
             * @param t A contiguous tensor of rows * cols elements.
             */
            SushiBLAS::Tensor row_channels(const SushiBLAS::Tensor& t, int64_t rows, int64_t cols)
            {
                const int64_t extents[4] = {1, 1, rows, cols};
                return SushiBLAS::Tensor(
                    t.storage, SushiRuntime::span<const int64_t>(extents, 4),
                    t.dtype, t.storage_offset, t.layout).transpose(2, 3);
            }

            /** @brief Holds the row count and the row length a [..., D] operand is read as. */
            struct RowExtents
            {
                int64_t rows = 0;  /**< @brief The product of every extent but the last. */
                int64_t width = 0; /**< @brief The last extent, D. */
            };

            /** @brief Returns the rows of @p shape; a shape with no axis or no element is fatal. */
            RowExtents row_extents(const LoweringContext& context, const Shape& shape)
            {
                SA_FATAL_IF(shape.rank() < 1 || shape.num_elements() < 1,
                            "{} (node {}) needs a [..., D] operand with an element; got {}",
                            context.name(), context.id(), shape.to_string());

                const int64_t width = shape[shape.rank() - 1];
                return RowExtents{shape.num_elements() / width, width};
            }

            /** @brief Writes the mean of each column of a `[rows, C]` view into a `[C]` vector. */
            void record_channel_mean(const LoweringContext& context, const SushiBLAS::Tensor& rows,
                                     SushiBLAS::Tensor& result)
            {
                SushiBLAS::Dispatch::execute_folding_axis_reduction<
                    SushiBLAS::Reduce::CompensatedSum>(
                    context.recorder(), rows, 0, result, Ops::K_BATCHNORM2D.name.data(),
                    Ops::K_BATCHNORM2D.id, SushiBLAS::Dispatch::ReduceIdentityTransform{},
                    SushiBLAS::Dispatch::MeanOfSum{});
            }

            /** @brief Normalises one NHWC element by its channel and writes the channel's inv_std. */
            struct NormaliseByChannel
            {
                std::size_t channels; /**< @brief The extent of the innermost axis. */

                /** @brief Writes y[i] and, for the first element of each channel, inv_std[i]. */
                template<typename T>
                void operator()(std::size_t i, const T* x, const T* mean, const T* variance,
                                const T* gamma, const T* beta, T* y, T* inv_std,
                                T epsilon) const
                {
                    const std::size_t c = i % channels;
                    const T inverse = T(1) / SushiBLAS::Dispatch::safe_sqrt(variance[c] + epsilon);
                    const T centred = x[i] - mean[c];

                    y[i] = centred * (gamma[c] * inverse) + beta[c];
                    if (i < channels)
                        inv_std[i] = inverse;
                }
            };

            /** @brief Multiplies one NHWC element of dy by the normalised input at its place. */
            struct NormalisedProduct
            {
                std::size_t channels; /**< @brief The extent of the innermost axis. */

                /** @brief Writes dy[i] * x_hat[i] into product[i]. */
                template<typename T>
                void operator()(std::size_t i, const T* dy, const T* x, const T* mean,
                                const T* inv_std, T* product) const
                {
                    const std::size_t c = i % channels;
                    const T shift = -(mean[c] * inv_std[c]);

                    product[i] = dy[i] * (x[i] * inv_std[c] + shift);
                }
            };

            /** @brief Computes one NHWC element of the input gradient of batch normalization. */
            struct InputGradient
            {
                std::size_t channels; /**< @brief The extent of the innermost axis. */

                /**
                 * @brief Writes dx[i] = gamma * inv_std * (dy - (dbeta + x_hat * dgamma) / rows).
                 * @param negative_inverse_rows -1 / rows in the element type.
                 */
                template<typename T>
                void operator()(std::size_t i, const T* dy, const T* x, const T* gamma,
                                const T* mean, const T* inv_std, const T* dgamma,
                                const T* dbeta, T* dx, T negative_inverse_rows) const
                {
                    const std::size_t c = i % channels;
                    const T x_hat = x[i] * inv_std[c] + (-(mean[c] * inv_std[c]));
                    const T direct = gamma[c] * inv_std[c];
                    const T hat_term = (direct * dgamma[c]) * negative_inverse_rows;
                    const T mean_term = (direct * dbeta[c]) * negative_inverse_rows;

                    dx[i] = dy[i] * direct + (x_hat * hat_term + mean_term);
                }
            };
        } // namespace

        Status lower_batchnorm2d(const LoweringContext& context) noexcept
        {
            context.require_arity(3, 4);

            const Shape& x_shape = context.input_value(0).shape;
            SA_FATAL_IF(x_shape.rank() != 4,
                        "BATCHNORM2D (node {}) needs a rank-4 [N,H,W,C] operand; got {}",
                        context.id(), x_shape.to_string());

            const SushiBLAS::Tensor& x = context.input(0);
            SA_FATAL_IF(!x.is_contiguous(),
                        "BATCHNORM2D (node {}) folds its statistics over a rank-2 view of its "
                        "operand, which a strided view would read wrong", context.id());

            const SushiBLAS::Tensor& gamma = context.input(1);
            const SushiBLAS::Tensor& beta = context.input(2);

            SA_TRY_ASSIGN(SushiBLAS::Tensor& y, context.output(0));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& mean, context.output(1));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& inv_std, context.output(2));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& variance, context.output(3));

            const int64_t channels = x_shape[3];
            const int64_t rows = x_shape[0] * x_shape[1] * x_shape[2];
            const double epsilon = context.node().attributes.get(0);

            record_channel_mean(context, channel_rows(x, rows, channels), mean);

            // y holds the squares until their means are taken; its own values are written last.
            const std::array<SushiBLAS::BroadcastOperand, 1> centre{
                {{&mean, SushiBLAS::BroadcastAxis::Trailing}}};
            SushiBLAS::Dispatch::execute_broadcast(
                context.recorder(), x, centre, y, Ops::K_BATCHNORM2D.name.data(),
                Ops::K_BATCHNORM2D.id,
                [](auto value, auto centre_value)
                {
                    const auto deviation = value - centre_value;
                    return deviation * deviation;
                });

            // variance stays biased and without epsilon; only inv_std receives it.
            record_channel_mean(context, channel_rows(y, rows, channels), variance);

            SushiBLAS::IndexOps index(context.recorder());
            index.for_each(
                static_cast<std::size_t>(x.num_elements),
                SushiBLAS::Dispatch::bind_writes(
                    SushiBLAS::Dispatch::bind_reads(
                        SushiBLAS::Dispatch::bind_scalars(
                            NormaliseByChannel{static_cast<std::size_t>(channels)},
                            SushiBLAS::Dispatch::ElementScalar(epsilon)),
                        SushiBLAS::Dispatch::read_as_element(x),
                        SushiBLAS::Dispatch::read_as_element(mean),
                        SushiBLAS::Dispatch::read_as_element(variance),
                        SushiBLAS::Dispatch::read_as_element(gamma),
                        SushiBLAS::Dispatch::read_as_element(beta)),
                    SushiBLAS::Dispatch::write_as_element(y),
                    SushiBLAS::Dispatch::write_as_element(inv_std)),
                SushiBLAS::OperationOptions{"sushiai.batchnorm2d.apply",
                                            SushiRuntime::Determinism::Bitwise});

            context.count(4);
            return Status();
        }

        Status lower_batchnorm2d_backward(const LoweringContext& context) noexcept
        {
            context.require_arity(5, 3);

            const Shape& x_shape = context.input_value(1).shape;
            SA_FATAL_IF(x_shape.rank() != 4,
                        "BATCHNORM2D_BACKWARD (node {}) needs a rank-4 [N,H,W,C] input; got {}",
                        context.id(), x_shape.to_string());

            const SushiBLAS::Tensor& dy = context.input(0);
            const SushiBLAS::Tensor& x = context.input(1);
            const SushiBLAS::Tensor& gamma = context.input(2);
            const SushiBLAS::Tensor& mean = context.input(3);
            const SushiBLAS::Tensor& inv_std = context.input(4);

            SA_FATAL_IF(!dy.is_contiguous() || !x.is_contiguous(),
                        "BATCHNORM2D_BACKWARD (node {}) folds over rank-2 views of its two "
                        "rank-4 operands, which a strided view would read wrong", context.id());

            SA_TRY_ASSIGN(SushiBLAS::Tensor& dx, context.output(0));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& dgamma, context.output(1));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& dbeta, context.output(2));

            const int64_t channels = x_shape[3];
            const int64_t rows = x_shape[0] * x_shape[1] * x_shape[2];
            const double inverse_rows = 1.0 / static_cast<double>(rows);
            const std::size_t elements = static_cast<std::size_t>(x.num_elements);

            SushiBLAS::ReductionOps reductions(context.recorder());
            SushiBLAS::IndexOps index(context.recorder());

            reductions.sum_along(channel_rows(dy, rows, channels), 0, dbeta);

            // dx holds dy * x_hat until its sums are taken; its own values are written after.
            index.for_each(
                elements,
                SushiBLAS::Dispatch::bind_writes(
                    SushiBLAS::Dispatch::bind_reads(
                        NormalisedProduct{static_cast<std::size_t>(channels)},
                        SushiBLAS::Dispatch::read_as_element(dy),
                        SushiBLAS::Dispatch::read_as_element(x),
                        SushiBLAS::Dispatch::read_as_element(mean),
                        SushiBLAS::Dispatch::read_as_element(inv_std)),
                    SushiBLAS::Dispatch::write_as_element(dx)),
                SushiBLAS::OperationOptions{"sushiai.batchnorm2d_backward.product",
                                            SushiRuntime::Determinism::Bitwise});
            reductions.sum_along(channel_rows(dx, rows, channels), 0, dgamma);

            index.for_each(
                elements,
                SushiBLAS::Dispatch::bind_writes(
                    SushiBLAS::Dispatch::bind_reads(
                        SushiBLAS::Dispatch::bind_scalars(
                            InputGradient{static_cast<std::size_t>(channels)},
                            SushiBLAS::Dispatch::ElementScalar(-inverse_rows)),
                        SushiBLAS::Dispatch::read_as_element(dy),
                        SushiBLAS::Dispatch::read_as_element(x),
                        SushiBLAS::Dispatch::read_as_element(gamma),
                        SushiBLAS::Dispatch::read_as_element(mean),
                        SushiBLAS::Dispatch::read_as_element(inv_std),
                        SushiBLAS::Dispatch::read_as_element(dgamma),
                        SushiBLAS::Dispatch::read_as_element(dbeta)),
                    SushiBLAS::Dispatch::write_as_element(dx)),
                SushiBLAS::OperationOptions{"sushiai.batchnorm2d_backward.dx",
                                            SushiRuntime::Determinism::Bitwise});

            context.count(4);
            return Status();
        }

        Status lower_channel_affine(const LoweringContext& context) noexcept
        {
            context.require_arity(3, 1);

            const SushiBLAS::Tensor& x = context.input(0);
            const SushiBLAS::Tensor& gamma = context.input(1);
            const SushiBLAS::Tensor& beta = context.input(2);
            SA_TRY_ASSIGN(SushiBLAS::Tensor& y, context.output(0));

            SushiBLAS::SpatialOps spatial(context.recorder());
            spatial.channel_affine(x, gamma, beta, y);

            context.count(1);
            return Status();
        }

        Status lower_batchnorm_fold(const LoweringContext& context) noexcept
        {
            context.require_arity(4, 2);

            const SushiBLAS::Tensor& gamma = context.input(0);
            const SushiBLAS::Tensor& beta = context.input(1);
            const SushiBLAS::Tensor& mean = context.input(2);
            const SushiBLAS::Tensor& variance = context.input(3);

            SA_TRY_ASSIGN(SushiBLAS::Tensor& scale, context.output(0));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& shift, context.output(1));

            const Shape& per_channel = context.input_value(3).shape;
            const DType dtype = context.input_value(3).dtype;
            const double epsilon = context.node().attributes.get(0);

            SA_TRY_ASSIGN(SushiBLAS::Tensor& ones, context.ones(per_channel, dtype));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& inv_std, context.scratch(0, per_channel, dtype));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& product, context.scratch(1, per_channel, dtype));

            SushiBLAS::BLASOps blas(context.recorder());
            SushiBLAS::ElementwiseOps elementwise(context.recorder());

            blas.copy(variance, inv_std);
            blas.axpy(epsilon, ones, inv_std);
            elementwise.sqrt(inv_std);
            elementwise.reciprocal(inv_std);

            elementwise.mul(gamma, inv_std, scale);
            elementwise.mul(mean, scale, product);
            elementwise.sub(beta, product, shift);

            context.count(7);
            return Status();
        }

        Status lower_layer_norm(const LoweringContext& context) noexcept
        {
            context.require_arity(3, 3);

            const RowExtents extents = row_extents(context, context.input_value(0).shape);
            const int64_t rows = extents.rows;
            const int64_t width = extents.width;

            const SushiBLAS::Tensor& x = context.input(0);
            SA_FATAL_IF(!x.is_contiguous(),
                        "LAYER_NORM (node {}) reads its operand as rows, which a strided view "
                        "would read wrong", context.id());

            const SushiBLAS::Tensor& gamma = context.input(1);
            const SushiBLAS::Tensor& beta = context.input(2);

            SA_TRY_ASSIGN(SushiBLAS::Tensor& y, context.output(0));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& mean, context.output(1));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& inv_std, context.output(2));

            const double inverse_width = 1.0 / static_cast<double>(width);
            const double epsilon = context.node().attributes.get(0);

            SushiBLAS::BLASOps blas(context.recorder());
            SushiBLAS::ElementwiseOps elementwise(context.recorder());
            SushiBLAS::ReductionOps reductions(context.recorder());

            const SushiBLAS::Tensor x_rows = channel_rows(x, rows, width);
            reductions.sum_along(x_rows, 1, mean);
            blas.scal(inverse_width, mean);

            // y is dead until the last call, so it holds the squared deviations plus epsilon.
            constexpr const char* K_DEVIATION_NAME = Ops::K_LAYER_NORM_DEVIATION.name.data();
            const std::array<SushiBLAS::BroadcastOperand, 1> centre{
                {{&mean, SushiBLAS::BroadcastAxis::Leading}}};
            SushiBLAS::Dispatch::execute_broadcast(
                context.recorder(), x, centre, y, K_DEVIATION_NAME,
                Ops::K_LAYER_NORM_DEVIATION.id,
                SushiBLAS::Dispatch::bind_scalars(
                    [](auto value, auto centre_value, auto stabiliser)
                    {
                        const auto deviation = value - centre_value;
                        return deviation * deviation + stabiliser;
                    },
                    SushiBLAS::Dispatch::ElementScalar(epsilon)),
                {epsilon});

            reductions.sum_along(channel_rows(y, rows, width), 1, inv_std);
            blas.scal(inverse_width, inv_std);
            elementwise.sqrt(inv_std);
            elementwise.reciprocal(inv_std);

            constexpr const char* K_APPLY_NAME = Ops::K_LAYER_NORM_APPLY.name.data();
            const std::array<SushiBLAS::BroadcastOperand, 4> affine{
                {{&mean, SushiBLAS::BroadcastAxis::Leading},
                 {&inv_std, SushiBLAS::BroadcastAxis::Leading},
                 {&gamma, SushiBLAS::BroadcastAxis::Trailing},
                 {&beta, SushiBLAS::BroadcastAxis::Trailing}}};
            SushiBLAS::Dispatch::execute_broadcast(
                context.recorder(), x, affine, y, K_APPLY_NAME,
                Ops::K_LAYER_NORM_APPLY.id,
                [](auto value, auto centre_value, auto scale, auto gain, auto offset)
                {
                    return (value - centre_value) * scale * gain + offset;
                });

            context.count(8);
            return Status();
        }

        Status lower_layer_norm_backward(const LoweringContext& context) noexcept
        {
            context.require_arity(5, 3);

            const RowExtents extents = row_extents(context, context.input_value(1).shape);
            const int64_t rows = extents.rows;
            const int64_t width = extents.width;

            const SushiBLAS::Tensor& dy = context.input(0);
            const SushiBLAS::Tensor& x = context.input(1);
            const SushiBLAS::Tensor& gamma = context.input(2);
            const SushiBLAS::Tensor& mean = context.input(3);
            const SushiBLAS::Tensor& inv_std = context.input(4);

            SA_FATAL_IF(!dy.is_contiguous() || !x.is_contiguous(),
                        "LAYER_NORM_BACKWARD (node {}) reads its two [..., D] operands as rows, "
                        "which a strided view would read wrong", context.id());

            SA_TRY_ASSIGN(SushiBLAS::Tensor& dx, context.output(0));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& dgamma, context.output(1));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& dbeta, context.output(2));

            const DType dtype = context.input_value(1).dtype;
            const double inverse_width = 1.0 / static_cast<double>(width);

            const Shape per_row({rows});
            const Shape per_column({width});
            const Shape matrix({rows, width});
            SA_TRY_ASSIGN(SushiBLAS::Tensor& shift, context.scratch(0, per_row, dtype));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& x_hat, context.scratch(1, matrix, dtype));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& product, context.scratch(2, matrix, dtype));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& scaled, context.scratch(3, matrix, dtype));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& row_sum, context.scratch(4, per_row, dtype));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& row_dot, context.scratch(5, per_row, dtype));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& mean_term, context.scratch(6, per_row, dtype));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& hat_term, context.scratch(7, per_row, dtype));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& zero_row, context.scratch(8, per_row, dtype));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& zero_column,
                          context.scratch(9, per_column, dtype));

            SushiBLAS::BLASOps blas(context.recorder());
            SushiBLAS::ElementwiseOps elementwise(context.recorder());
            SushiBLAS::ReductionOps reductions(context.recorder());
            SushiBLAS::SpatialOps spatial(context.recorder());
            SushiBLAS::RandomOps random(context.recorder(), context.stream());

            elementwise.mul(mean, inv_std, shift);
            blas.scal(-1.0, shift);
            SushiBLAS::Tensor x_hat_by_row = row_channels(x_hat, rows, width);
            spatial.channel_affine(row_channels(x, rows, width), inv_std, shift, x_hat_by_row);

            const SushiBLAS::Tensor dy_rows = channel_rows(dy, rows, width);
            reductions.sum_along(dy_rows, 0, dbeta);

            elementwise.mul(dy_rows, x_hat, product);
            reductions.sum_along(product, 0, dgamma);

            random.constant(zero_column, 0.0);
            random.constant(zero_row, 0.0);
            SushiBLAS::Tensor scaled_columns = column_channels(scaled, rows, width);
            spatial.channel_affine(column_channels(dy, rows, width), gamma, zero_column,
                                   scaled_columns);

            reductions.sum_along(scaled, 1, row_sum);
            elementwise.mul(scaled, x_hat, product);
            reductions.sum_along(product, 1, row_dot);

            elementwise.mul(row_sum, inv_std, mean_term);
            blas.scal(-inverse_width, mean_term);
            elementwise.mul(row_dot, inv_std, hat_term);
            blas.scal(-inverse_width, hat_term);

            // dx = inv_std * (g - mean(g) - x_hat * mean(g * x_hat)), with g = dy * gamma.
            SushiBLAS::Tensor dx_by_row = row_channels(dx, rows, width);
            spatial.channel_affine(row_channels(scaled, rows, width), inv_std, mean_term,
                                   dx_by_row);
            SushiBLAS::Tensor correction_by_row = row_channels(product, rows, width);
            spatial.channel_affine(x_hat_by_row, hat_term, zero_row, correction_by_row);

            SushiBLAS::Tensor dx_rows = channel_rows(dx, rows, width);
            blas.axpy(1.0, product, dx_rows);

            context.count(19);
            return Status();
        }
    } // namespace Graph
} // namespace SushiAI
