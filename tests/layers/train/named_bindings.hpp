/**************************************************************************/
/* named_bindings.hpp                                                     */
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
 * @file named_bindings.hpp
 * @brief Declares the parameter bindings the group assigner tests sort.
 * @author Mustafa Garip
 */

#pragma once

#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/train/training_graph.hpp>

namespace SushiAI
{
    namespace Test
    {
        /** @brief Returns a binding called @p name of the role @p role, with no graph value. */
        inline Train::ParameterBinding named_binding(
            std::string name, NN::ParameterRole role = NN::ParameterRole::Weight)
        {
            Train::ParameterBinding binding;
            binding.name = std::move(name);
            binding.role = role;
            return binding;
        }

        /** @brief Views @p bindings as the span an assigner takes. */
        inline SushiRuntime::span<const Train::ParameterBinding> span_of(
            const std::vector<Train::ParameterBinding>& bindings)
        {
            return SushiRuntime::span<const Train::ParameterBinding>(bindings.data(),
                                                                     bindings.size());
        }

        /** @brief Parses @p text as the 'parameter_groups' value of a training file. */
        inline Config::Value groups_section(std::string_view text)
        {
            return require_value(Config::parse_json(text, "<test>"));
        }

    } // namespace Test
} // namespace SushiAI
