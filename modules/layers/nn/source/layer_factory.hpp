/**************************************************************************/
/* layer_factory.hpp                                                      */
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

/**
 * @file layer_factory.hpp
 * @brief Defines how a layer factory wraps the layer it built from a row.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string_view>
#include <utility>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/layer.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace Detail
        {
            /**
             * @brief Asks @p layer for its output shape and wraps both as a Layer.
             * @param input The per-sample shape entering @p layer.
             * @param context Prefixes the layer's own complaint about @p input or its settings.
             * @return The layer, or the refusal of its output_shape() under @p context.
             */
            template<typename L>
            [[nodiscard]] Result<std::unique_ptr<Layer>> adapt_layer(L layer, const Shape& input,
                                                                     std::string_view context)
            {
                const Result<Shape> output = layer.output_shape(input);
                if (!output.has_value())
                    return SA_ANNOTATE(output.status(), "{}", context);

                std::unique_ptr<Layer> adapted =
                    std::make_unique<LayerAdapter<L>>(std::move(layer), output.value());
                return std::move(adapted);
            }

            /** @brief Builds a layer of type @p L from a row that states no key. */
            template<typename L>
            [[nodiscard]] Result<std::unique_ptr<Layer>> make_keyless_layer(
                const Shape& input, const Config::Value& attributes, std::string_view context)
            {
                SA_TRY(attributes.reject_unknown_keys(
                    context, SushiRuntime::span<const std::string_view>()));
                return adapt_layer(L{}, input, context);
            }
        } // namespace Detail
    } // namespace NN
} // namespace SushiAI
