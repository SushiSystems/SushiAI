/**************************************************************************/
/* layer_registry.hpp                                                     */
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
 * @file layer_registry.hpp
 * @brief Declares layer registry entries and factory functions for model building.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/layer.hpp>
#include <SushiAI/nn/layer_stack.hpp>

namespace SushiAI
{
    namespace NN
    {
        /** @brief The registry of node and layer rows; declared in node_registry.hpp. */
        class NodeRegistry;

        /**
         * @brief Builds one layer from its spec.
         * @param input The per-sample shape entering it, batch axis excluded.
         * @param attributes The layer's own keys; the factory rejects any it does not know.
         * @param context What to call this layer in a diagnostic, e.g. "layer 3 'linear'".
         * @return The layer, or InvalidDescription when a key, a value or @p input does not fit.
         */
        using LayerFactory = Result<std::unique_ptr<Layer>> (*)(const Shape& input,
                                                                const Config::Value& attributes,
                                                                std::string_view context);

        /**
         * @struct LayerEntry
         * @brief Holds one layer row of a NodeRegistry.
         */
        struct LayerEntry
        {
            /** @brief The "type" a model.json spells. */
            std::string_view type;

            /** @brief What builds it. */
            LayerFactory make;
        };

        /**
         * @brief Adds every layer and node type of this module to @p registry.
         * @return InvalidDescription when @p registry already holds one of those types.
         */
        [[nodiscard]] Status register_layers(NodeRegistry& registry) noexcept;

        /**
         * @brief Builds the whole layer stack, chaining each layer's per-sample shape.
         * @param registry Its layer rows are the types a row of @p model may name.
         * @param model The model architecture; each row reads the row before it, row 0 the
         *        input, and "outputs" is empty or publishes the last row whole.
         * @return The stack, or InvalidDescription when a layer type is unknown, attributes are
         *         invalid, or @p model is no chain.
         */
        [[nodiscard]] Result<LayerStack> build_layer_stack(const NodeRegistry& registry,
                                                           const Config::ModelSpec& model) noexcept;

    } // namespace NN
} // namespace SushiAI
