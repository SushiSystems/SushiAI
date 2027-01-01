/**************************************************************************/
/* convolution.cpp                                                        */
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
 * @file convolution.cpp
 * @brief Implements the lowering rows of the fused convolutions.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/lowering/convolution.hpp>

#include <array>
#include <cstdint>
#include <SushiRuntime/core/span.hpp>
#include <SushiBLAS/geometry/convolution_activation.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/spatial/spatial.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/lowering/context.hpp>
#include <SushiAI/shape/shape.hpp>

#include "tensor_views.hpp"
#include "window_geometry.hpp"

namespace SushiAI
{
    namespace Graph
    {
        namespace
        {
            /** @brief Holds the four extents of a tensor. */
            using Extents = std::array<std::int64_t, 4>;

            /** @brief Returns @p tensor seen as four axes of the extents @p dims. */
            [[nodiscard]] SushiBLAS::Tensor view_of(const LoweringContext& context,
                                                    const SushiBLAS::Tensor& tensor,
                                                    const Extents& dims)
            {
                return Detail::view_as(
                    context, tensor,
                    SushiRuntime::span<const std::int64_t>(dims.data(), dims.size()));
            }

            /** @brief Returns the extents of a bank of @p filters windows of @p g. */
            [[nodiscard]] Extents bank_of(const SushiBLAS::Spatial::ConvGeometry& g,
                                          std::int64_t filters, std::int64_t channels)
            {
                return Extents{filters, g.kernel_h, g.kernel_w, channels};
            }

            /** @brief Records the node's convolution with @p activation behind it. */
            [[nodiscard]] Status record_convolution(
                const LoweringContext& context,
                const SushiBLAS::Spatial::ConvolutionActivation& activation)
            {
                context.require_arity_at_least(2, 1);

                const SushiBLAS::Spatial::ConvGeometry g =
                    Detail::blas_geometry_of(context.node());
                const SushiBLAS::Tensor filters =
                    view_of(context, context.input(1),
                            bank_of(g, context.output_value(0).shape[3],
                                    context.input_value(0).shape[3]));
                const SushiBLAS::Tensor* const bias =
                    context.node().inputs.size() > 2 ? &context.input(2) : nullptr;
                SA_TRY_ASSIGN(SushiBLAS::Tensor& out, context.output(0));

                SushiBLAS::SpatialOps spatial(context.recorder());
                spatial.convolution(context.input(0), filters, bias, out, g, activation);
                context.count(1);
                return Status();
            }
        } // namespace

        Status lower_convolution(const LoweringContext& context) noexcept
        {
            return record_convolution(context, {});
        }

        Status lower_convolution_silu(const LoweringContext& context) noexcept
        {
            return record_convolution(context, {SushiBLAS::Spatial::ActivationKind::SiLU, 0.0f});
        }

        Status lower_convolution_mish(const LoweringContext& context) noexcept
        {
            return record_convolution(context, {SushiBLAS::Spatial::ActivationKind::Mish, 0.0f});
        }

        Status lower_convolution_leaky_relu(const LoweringContext& context) noexcept
        {
            const float slope = static_cast<float>(context.node().attributes.get(8));
            return record_convolution(context,
                                      {SushiBLAS::Spatial::ActivationKind::LeakyReLU, slope});
        }

        Status lower_convolution_backward_input(const LoweringContext& context) noexcept
        {
            context.require_arity(2, 1);

            const SushiBLAS::Spatial::ConvGeometry g = Detail::blas_geometry_of(context.node());
            const Detail::WindowCounts windows = Detail::window_counts_of(context);
            const Shape& image = context.output_value(0).shape;
            const std::int64_t filters = context.input_value(1).shape[0];
            const SushiBLAS::Tensor dy =
                view_of(context, context.input(0),
                        Extents{image[0], windows.height, windows.width, filters});
            const SushiBLAS::Tensor bank =
                view_of(context, context.input(1), bank_of(g, filters, image[3]));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& dx, context.output(0));

            SushiBLAS::SpatialOps spatial(context.recorder());
            spatial.convolution_backward(dy, bank, dx, g);
            context.count(1);
            return Status();
        }

        Status lower_convolution_backward_weight(const LoweringContext& context) noexcept
        {
            context.require_arity(2, 1);

            const SushiBLAS::Spatial::ConvGeometry g = Detail::blas_geometry_of(context.node());
            const Detail::WindowCounts windows = Detail::window_counts_of(context);
            const Shape& image = context.input_value(1).shape;
            const std::int64_t filters = context.output_value(0).shape[0];
            const SushiBLAS::Tensor dy =
                view_of(context, context.input(0),
                        Extents{image[0], windows.height, windows.width, filters});
            SA_TRY_ASSIGN(const SushiBLAS::Tensor& rows, context.output(0));
            SushiBLAS::Tensor dweights = view_of(context, rows, bank_of(g, filters, image[3]));

            SushiBLAS::SpatialOps spatial(context.recorder());
            spatial.convolution_weights_backward(dy, context.input(1), dweights, g);
            context.count(1);
            return Status();
        }
    } // namespace Graph
} // namespace SushiAI
