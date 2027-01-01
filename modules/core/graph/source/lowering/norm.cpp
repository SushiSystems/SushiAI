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

#include <cstddef>
#include <cstdint>
#include <SushiRuntime/core/span.hpp>
#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/elementwise/elementwise.hpp>
#include <SushiBLAS/geometry/convolution_activation.hpp>
#include <SushiBLAS/random/random.hpp>
#include <SushiBLAS/reductions/reductions.hpp>
#include <SushiBLAS/spatial/spatial.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/device_kernels/graph_kernels.hpp>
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

            /** @brief Names the kernels a batch normalization and its gradient are recorded as. */
            struct BatchNormTasks
            {
                const char* first;  /**< The pass that folds the rows of each channel. */
                const char* second; /**< The pass that writes the image. */
            };

            /** @brief Holds the slot of the slope of a leaky ReLU behind a batch normalization. */
            constexpr std::size_t K_NORM_SLOPE_SLOT = 1;

            /** @brief Returns the leaky ReLU of the slope the node holds. */
            SushiBLAS::Spatial::ConvolutionActivation leaky_relu_of(const LoweringContext& context)
            {
                return {SushiBLAS::Spatial::ActivationKind::LeakyReLU,
                        static_cast<float>(context.node().attributes.get(K_NORM_SLOPE_SLOT))};
            }

            /** @brief Stops the process unless @p tensor is a contiguous [N, H, W, C] image. */
            void require_image(const LoweringContext& context, const SushiBLAS::Tensor& tensor)
            {
                SA_FATAL_IF(tensor.rank != 4 || !tensor.is_contiguous(),
                            "{} (node {}) folds the rows of its images, so each must be a "
                            "contiguous [N, H, W, C] tensor; one has rank {} or a stride",
                            context.name(), context.id(), tensor.rank);
            }

            /** @brief Records a batch normalization with @p activation behind it. */
            Status record_batchnorm2d(const LoweringContext& context, const BatchNormTasks& tasks,
                                      const SushiBLAS::Spatial::ConvolutionActivation& activation)
            {
                context.require_arity(3, 4);

                const SushiBLAS::Tensor& x = context.input(0);
                require_image(context, x);
                SA_TRY_ASSIGN(SushiBLAS::Tensor& y, context.output(0));
                SA_TRY_ASSIGN(SushiBLAS::Tensor& mean, context.output(1));
                SA_TRY_ASSIGN(SushiBLAS::Tensor& inv_std, context.output(2));
                SA_TRY_ASSIGN(SushiBLAS::Tensor& variance, context.output(3));

                DeviceKernels::record_batchnorm_statistics(
                    context.recorder(), x, context.node().attributes.get(0), mean, variance,
                    inv_std, tasks.first, context.node().op);
                DeviceKernels::record_batchnorm_apply(
                    context.recorder(), x,
                    DeviceKernels::BatchNormTerms{mean, inv_std, context.input(1),
                                                  &context.input(2), activation},
                    y, tasks.second);

                context.count(2);
                return Status();
            }

            /**
             * @brief Records the gradients of a batch normalization with @p activation behind it.
             * @param beta The shifts, or null for Identity.
             */
            Status record_batchnorm2d_backward(
                const LoweringContext& context, const BatchNormTasks& tasks,
                const SushiBLAS::Tensor* beta, const SushiBLAS::Tensor& mean,
                const SushiBLAS::Tensor& inv_std,
                const SushiBLAS::Spatial::ConvolutionActivation& activation)
            {
                const SushiBLAS::Tensor& dy = context.input(0);
                const SushiBLAS::Tensor& x = context.input(1);
                require_image(context, dy);
                require_image(context, x);
                SA_TRY_ASSIGN(SushiBLAS::Tensor& dx, context.output(0));
                SA_TRY_ASSIGN(SushiBLAS::Tensor& dgamma, context.output(1));
                SA_TRY_ASSIGN(SushiBLAS::Tensor& dbeta, context.output(2));

                const DeviceKernels::BatchNormTerms terms{mean, inv_std, context.input(2), beta,
                                                          activation};
                DeviceKernels::record_batchnorm_gradient_sums(context.recorder(), dy, x, terms,
                                                              dgamma, dbeta, tasks.first,
                                                              context.node().op);
                DeviceKernels::record_batchnorm_backward_dx(context.recorder(), dy, x, terms,
                                                            dgamma, dbeta, dx, tasks.second);

                context.count(2);
                return Status();
            }

            /** @brief Records the gradients of a node whose fourth operand is the shifts. */
            Status record_activated_backward(
                const LoweringContext& context, const BatchNormTasks& tasks,
                const SushiBLAS::Spatial::ConvolutionActivation& activation)
            {
                context.require_arity(6, 3);
                return record_batchnorm2d_backward(context, tasks, &context.input(3),
                                                   context.input(4), context.input(5), activation);
            }
        } // namespace

        Status lower_batchnorm2d(const LoweringContext& context) noexcept
        {
            return record_batchnorm2d(
                context, {"sushiai.batchnorm2d.statistics", "sushiai.batchnorm2d.apply"}, {});
        }

        Status lower_batchnorm2d_silu(const LoweringContext& context) noexcept
        {
            return record_batchnorm2d(
                context,
                {"sushiai.batchnorm2d_silu.statistics", "sushiai.batchnorm2d_silu.apply"},
                {SushiBLAS::Spatial::ActivationKind::SiLU, 0.0f});
        }

        Status lower_batchnorm2d_mish(const LoweringContext& context) noexcept
        {
            return record_batchnorm2d(
                context,
                {"sushiai.batchnorm2d_mish.statistics", "sushiai.batchnorm2d_mish.apply"},
                {SushiBLAS::Spatial::ActivationKind::Mish, 0.0f});
        }

        Status lower_batchnorm2d_leaky_relu(const LoweringContext& context) noexcept
        {
            return record_batchnorm2d(context,
                                      {"sushiai.batchnorm2d_leaky_relu.statistics",
                                       "sushiai.batchnorm2d_leaky_relu.apply"},
                                      leaky_relu_of(context));
        }

        Status lower_batchnorm2d_backward(const LoweringContext& context) noexcept
        {
            context.require_arity(5, 3);
            return record_batchnorm2d_backward(
                context, {"sushiai.batchnorm2d_backward.sums", "sushiai.batchnorm2d_backward.dx"},
                nullptr, context.input(3), context.input(4), {});
        }

        Status lower_batchnorm2d_silu_backward(const LoweringContext& context) noexcept
        {
            return record_activated_backward(context,
                                             {"sushiai.batchnorm2d_silu_backward.sums",
                                              "sushiai.batchnorm2d_silu_backward.dx"},
                                             {SushiBLAS::Spatial::ActivationKind::SiLU, 0.0f});
        }

        Status lower_batchnorm2d_mish_backward(const LoweringContext& context) noexcept
        {
            return record_activated_backward(context,
                                             {"sushiai.batchnorm2d_mish_backward.sums",
                                              "sushiai.batchnorm2d_mish_backward.dx"},
                                             {SushiBLAS::Spatial::ActivationKind::Mish, 0.0f});
        }

        Status lower_batchnorm2d_leaky_relu_backward(const LoweringContext& context) noexcept
        {
            return record_activated_backward(context,
                                             {"sushiai.batchnorm2d_leaky_relu_backward.sums",
                                              "sushiai.batchnorm2d_leaky_relu_backward.dx"},
                                             leaky_relu_of(context));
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
            DeviceKernels::record_layer_norm_deviation(
                context.recorder(), x, mean, y, epsilon, Ops::K_LAYER_NORM_DEVIATION.name.data(),
                Ops::K_LAYER_NORM_DEVIATION.id);

            reductions.sum_along(channel_rows(y, rows, width), 1, inv_std);
            blas.scal(inverse_width, inv_std);
            elementwise.sqrt(inv_std);
            elementwise.reciprocal(inv_std);

            DeviceKernels::record_layer_norm_apply(
                context.recorder(), x, mean, inv_std, gamma, beta, y,
                Ops::K_LAYER_NORM_APPLY.name.data(), Ops::K_LAYER_NORM_APPLY.id);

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
