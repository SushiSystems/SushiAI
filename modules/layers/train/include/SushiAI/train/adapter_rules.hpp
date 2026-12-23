/**************************************************************************/
/* adapter_rules.hpp                                                      */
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
 * @file adapter_rules.hpp
 * @brief Declares the "adapters" block of a training file and its attachment to a model.
 * @author Mustafa Garip
 */

#pragma once

#include <string>
#include <string_view>
#include <vector>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/adapter_options.hpp>
#include <SushiAI/nn/adapter_registry.hpp>

namespace SushiAI
{
    namespace NN
    {
        class ModelGraph;
    } // namespace NN

    namespace Train
    {
        /** @brief What the "adapters" block of a training file states. */
        struct AdapterPlan
        {
            NN::AdapterEntry kind;            /**< @brief The adapter type attached. */
            NN::AdapterOptions options;       /**< @brief Its numbers. */
            std::vector<std::string> targets; /**< @brief Whole-name patterns of layers. */
            double lora_plus_ratio = 1.0;     /**< @brief The rate multiplier of "lora_b". */
        };

        /**
         * @brief Reads the "adapters" block, an object with "type" and "targets".
         * @return InvalidDescription for a key, a type, a number or a pattern it cannot use.
         */
        [[nodiscard]] Result<AdapterPlan> read_adapter_plan(const Config::Value& section,
                                                            std::string_view context) noexcept;

        /**
         * @brief Attaches the adapter of @p plan to every layer of @p model a target names.
         * @return InvalidDescription for a target that names no layer with a weight.
         */
        [[nodiscard]] Status attach_adapters(NN::ModelGraph& model,
                                             const AdapterPlan& plan) noexcept;

        /**
         * @brief Freezes every parameter of @p model that no weight adapter declared.
         * @pre @p model has been traced once with its adapters attached.
         */
        void freeze_outside_adapters(NN::ModelGraph& model) noexcept;

    } // namespace Train
} // namespace SushiAI
