/**************************************************************************/
/* optimizer_registry.cpp                                                 */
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
 * @file optimizer_registry.cpp
 * @brief Implements registry entries and factory functions for optimizer instantiation.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/optimizer_registry.hpp>

#include <cstddef>
#include <string>
#include <utility>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/registry.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Optim
    {
        Result<std::unique_ptr<Optimizer>> make_optimizer(
            ExecutionBackend& backend, std::string_view type,
            std::vector<ParameterSlot> parameters, const Config::Value& attributes,
            std::string_view context, std::vector<ParameterGroup> groups) noexcept
        {
            SA_TRY_ASSIGN(const OptimizerEntry& entry,
                          Config::find_entry(K_OPTIMIZER_REGISTRY, type, "optimizer type"));
            SA_TRY_ASSIGN(std::unique_ptr<Optimizer> made,
                          entry.make(backend, std::move(parameters), attributes, context,
                                     std::move(groups)));

            for (const ParameterGroup& group : made->groups())
            {
                SA_FAIL_IF(group.warmup_momentum && !made->takes_momentum_warmup(),
                           StatusCode::InvalidDescription,
                           "{}: the '{}' optimizer holds no momentum, so it takes no warmup "
                           "of it; remove 'momentum' from 'warmup' or state a positive "
                           "momentum",
                           context, type);
            }

            return std::move(made);
        }

        Result<std::unique_ptr<Optimizer>> make_composite_of_rows(
            ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
            const Config::Value& attributes, std::string_view context,
            std::vector<ParameterGroup> groups) noexcept
        {
            return make_composite(backend, std::move(parameters), attributes, context,
                                  std::move(groups), &make_optimizer);
        }

    } // namespace Optim
} // namespace SushiAI
