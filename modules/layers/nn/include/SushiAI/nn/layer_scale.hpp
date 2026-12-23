/**************************************************************************/
/* layer_scale.hpp                                                        */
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
 * @file layer_scale.hpp
 * @brief Declares LayerScale, which multiplies each channel by a learned factor.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <tuple>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/node.hpp>
#include <SushiAI/nn/trace.hpp>

namespace SushiAI
{
    namespace NN
    {
        /** @brief Holds the gain a "layerscale" row starts from when it states none. */
        inline constexpr double K_LAYER_SCALE_INIT = 1e-5;

        /** @brief Multiplies the last axis by a learned per-channel gain that starts small. */
        struct LayerScale
        {
            int64_t dim = 0;                        /**< Extent of the last axis. */
            double init_value = K_LAYER_SCALE_INIT; /**< Every gain's starting value. */
            Parameter weight{};                     /**< The [dim] gain, never decayed. */

            /** @brief Lists the gain. */
            static constexpr auto fields() noexcept
            {
                return std::tuple{field("weight", &LayerScale::weight)};
            }

            /**
             * @brief Emits @p x times the gain.
             * @return The value, or @p x after trace.fail() for an input that does not fit.
             */
            Graph::ValueID forward(const Trace& trace, Graph::ValueID x) noexcept;

            /** @brief Returns @p input, the shape the layer keeps. */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(TraceModule<LayerScale>, "LayerScale must satisfy the TraceModule contract");

        /**
         * @brief Builds a LayerScale node from the optional "init_value".
         * @return The node, or InvalidDescription when @p inputs or the key does not fit.
         */
        [[nodiscard]] Result<std::unique_ptr<Node>> make_layer_scale_node(
            ShapeSpan inputs, const Config::Value& attributes, std::string_view context) noexcept;

    } // namespace NN
} // namespace SushiAI
