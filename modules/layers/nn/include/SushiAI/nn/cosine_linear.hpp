/**************************************************************************/
/* cosine_linear.hpp                                                      */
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
 * @file cosine_linear.hpp
 * @brief Declares CosineLinear, the head whose outputs are cosines to learned prototypes.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <tuple>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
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

        /**
         * @struct CosineLinear
         * @brief Emits the cosine of each input row against each of out_features prototypes.
         *
         * Both the rows and the prototypes are scaled to unit length, so every output lies in
         * [-1, 1]. The layer has no bias; a margin objective applies the scale.
         */
        struct CosineLinear
        {
            /** @brief Input features per sample, the embedding width. */
            int64_t in_features = 0;

            /** @brief The number of prototypes. */
            int64_t out_features = 0;

            /** @brief The [out_features, in_features] prototypes. */
            Parameter weight{};

            /** @brief This layer's parameters, for the generic walk. */
            static constexpr auto fields() noexcept
            {
                return std::tuple{
                    field("weight", &CosineLinear::weight),
                };
            }

            /**
             * @brief Traces the cosines of @p input to the prototypes.
             * @param input An [N, in_features] value.
             * @return The [N, out_features] cosines, the failure of @p input, or
             *         InvalidDescription for an input the layer refuses.
             */
            Graph::Traced forward(const Graph::GraphBuilder& builder,
                                  const Graph::Traced& input) noexcept;

            /**
             * @brief Computes the per-sample shape forward() produces.
             * @return [out_features], or InvalidDescription for a shape that does not fit.
             */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(Module<CosineLinear>, "CosineLinear must satisfy the Module contract");

        /**
         * @brief Builds a @c CosineLinear from "units".
         * @param input The predecessor's per-sample shape; must be rank 1, [features].
         * @return The layer, or InvalidDescription for a key or a shape it refuses.
         */
        [[nodiscard]] Result<std::unique_ptr<Layer>> make_cosine_linear(
            const Shape& input, const Config::Value& attributes, std::string_view context) noexcept;
    } // namespace NN
} // namespace SushiAI
