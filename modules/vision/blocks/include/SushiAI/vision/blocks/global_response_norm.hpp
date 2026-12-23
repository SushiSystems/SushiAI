/**************************************************************************/
/* global_response_norm.hpp                                               */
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
 * @file global_response_norm.hpp
 * @brief Declares GlobalResponseNorm, the channel competition of ConvNeXt V2.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <tuple>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace Vision::Blocks
    {
        /** @brief Holds the epsilon GlobalResponseNorm adds to the mean norm. */
        inline constexpr double K_RESPONSE_NORM_EPSILON = 1e-6;

        /**
         * @brief Computes weight * x * n + bias + x over a [N, H, W, C] value, where n is each
         *        channel's L2 norm over H and W divided by the mean norm of all channels.
         */
        struct GlobalResponseNorm
        {
            std::int64_t channels = 0; /**< Extent of the last axis. */
            NN::Parameter weight{};    /**< [channels] gain, zero at the start. */
            NN::Parameter bias{};      /**< [channels] shift, zero at the start. */

            /** @brief Lists the gain and the shift. */
            static constexpr auto fields() noexcept
            {
                return std::tuple{NN::field("weight", &GlobalResponseNorm::weight),
                                  NN::field("bias", &GlobalResponseNorm::bias)};
            }

            /** @brief Traces the normalisation over @p x; the trace fails when it does not fit. */
            Graph::ValueID forward(const NN::Trace& trace, Graph::ValueID x) noexcept;

            /** @brief Returns @p input, the shape the layer keeps. */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(NN::TraceModule<GlobalResponseNorm>,
                      "GlobalResponseNorm must satisfy the TraceModule contract");
    } // namespace Vision::Blocks
} // namespace SushiAI
