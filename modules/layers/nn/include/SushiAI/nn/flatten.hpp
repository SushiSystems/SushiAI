/**************************************************************************/
/* flatten.hpp                                                            */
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
 * @file flatten.hpp
 * @brief Declares the Flatten layer, which folds every per-sample axis into one.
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

        /** @brief Folds [N, d1, ..., dk] into [N, d1 * ... * dk] without moving data. */
        struct Flatten
        {
            /** @brief Lists this layer's parameters, of which there are none. */
            static constexpr auto fields() noexcept
            {
                return std::tuple<>{};
            }

            /**
             * @brief Traces the layer as one RESHAPE, or as nothing for a rank-2 input.
             * @param input An NHWC input of rank 2 or more, batch axis first.
             * @return The [N, d1 * ... * dk] result, @p input itself when it is rank 2; the failure
             *         of @p input, or InvalidDescription for an input the layer refuses.
             */
            Graph::Traced forward(const Graph::GraphBuilder& builder,
                                  const Graph::Traced& input) const noexcept;

            /**
             * @brief Computes the per-sample shape forward() produces.
             * @param input A per-sample shape of rank 1 or more.
             * @return The rank-1 shape holding the element count of @p input, or
             *         InvalidDescription for a rank-0 @p input.
             */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(Module<Flatten>, "Flatten must satisfy the Module contract");

        /**
         * @brief Builds a @c Flatten, which takes no key.
         * @param input The predecessor's per-sample shape, of rank 1 or more.
         */
        [[nodiscard]] Result<std::unique_ptr<Layer>> make_flatten(
            const Shape& input, const Config::Value& attributes, std::string_view context) noexcept;
    } // namespace NN
} // namespace SushiAI
