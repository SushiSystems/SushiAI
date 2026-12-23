/**************************************************************************/
/* unflatten.hpp                                                          */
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
 * @file unflatten.hpp
 * @brief Declares the layer that gives a flat feature vector its image shape.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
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

        /** @brief Views an [N, height * width * channels] value as [N, height, width, channels]. */
        struct Unflatten
        {
            /** @brief Holds the image height each sample is given. */
            int64_t height = 0;

            /** @brief Holds the image width each sample is given. */
            int64_t width = 0;

            /** @brief Holds the channel count each sample is given. */
            int64_t channels = 0;

            /** @brief Lists this layer's parameters, of which there are none. */
            static constexpr auto fields() noexcept
            {
                return std::tuple<>{};
            }

            /**
             * @brief Traces a RESHAPE of @p input to [N, height, width, channels].
             * @param input An NHWC [N, height * width * channels] value.
             * @return The reshaped value; the failure of @p input,
             *         or InvalidDescription for an input the layer refuses.
             */
            Graph::Traced forward(const Graph::GraphBuilder& builder,
                                  const Graph::Traced& input) const noexcept;

            /**
             * @brief Computes the per-sample shape forward() produces.
             * @param input The per-sample [height * width * channels] shape.
             * @return The per-sample [height, width, channels] shape, or
             *         InvalidDescription for non-positive extents or another @p input.
             */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(Module<Unflatten>, "Unflatten must satisfy the Module contract");

        /**
         * @brief Builds an @c Unflatten from "height", "width" and "channels", all required.
         * @param input The predecessor's per-sample shape; must be [height * width * channels].
         */
        [[nodiscard]] Result<std::unique_ptr<Layer>> make_unflatten(
            const Shape& input, const Config::Value& attributes, std::string_view context) noexcept;
    } // namespace NN
} // namespace SushiAI
