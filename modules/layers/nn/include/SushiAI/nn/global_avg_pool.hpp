/**************************************************************************/
/* global_avg_pool.hpp                                                    */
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
 * @file global_avg_pool.hpp
 * @brief Declares the layer that averages every spatial plane down to one value per channel.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string_view>
#include <tuple>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/nn/module.hpp>

namespace SushiAI
{
    namespace Config
    {
        class Value;
    } // namespace Config

    namespace NN
    {
        class Layer;

        /** @brief Averages an [N, H, W, C] activation over H and W, giving [N, C]. */
        struct GlobalAvgPool
        {
            /** @brief Lists this layer's parameters, of which there are none. */
            static constexpr auto fields() noexcept
            {
                return std::tuple<>{};
            }

            /**
             * @brief Traces the spatial mean of @p input.
             * @param input An NHWC [N, H, W, C] value.
             * @return The [N, C] result; the failure of @p input,
             *         or InvalidDescription for an input the layer refuses.
             */
            Graph::Traced forward(const Graph::GraphBuilder& builder,
                                  const Graph::Traced& input) const noexcept;

            /**
             * @brief Computes the per-sample shape forward() produces.
             * @param input A per-sample [H, W, C] shape.
             * @return The per-sample [C] shape, or InvalidDescription for an @p input
             *         that is not rank 3.
             */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(Module<GlobalAvgPool>, "GlobalAvgPool must satisfy the Module contract");

        /**
         * @brief Builds a @c GlobalAvgPool, which takes no key.
         * @param input The predecessor's per-sample shape; must be rank 3, [H, W, C].
         */
        [[nodiscard]] Result<std::unique_ptr<Layer>> make_global_avgpool(
            const Shape& input, const Config::Value& attributes, std::string_view context) noexcept;
    } // namespace NN
} // namespace SushiAI
