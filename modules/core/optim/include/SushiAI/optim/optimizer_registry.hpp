/**************************************************************************/
/* optimizer_registry.hpp                                                 */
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
 * @file optimizer_registry.hpp
 * @brief Declares registry entries and factory functions for optimizer instantiation.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <memory>
#include <string_view>
#include <vector>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/adamw.hpp>
#include <SushiAI/optim/adopt.hpp>
#include <SushiAI/optim/composite_optimizer.hpp>
#include <SushiAI/optim/lamb.hpp>
#include <SushiAI/optim/lion.hpp>
#include <SushiAI/optim/muon.hpp>
#include <SushiAI/optim/musgd.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/schedule_free_adamw.hpp>
#include <SushiAI/optim/schedule_free_sgd.hpp>
#include <SushiAI/optim/sgd.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /**
         * @brief Builds one optimizer over @p parameters from its configuration.
         * @param backend Allocates its state buffers and runs its update; must outlive it.
         * @param attributes The optimizer's own keys; the factory rejects any it does not know.
         * @param context What to call this optimizer in a diagnostic.
         * @param groups The groups the slots name by group_id; empty is one that changes nothing.
         * @return The optimizer, or the failure that refused its configuration.
         */
        using OptimizerFactory = Result<std::unique_ptr<Optimizer>> (*)(
            ExecutionBackend& backend,
            std::vector<ParameterSlot> parameters,
            const Config::Value& attributes,
            std::string_view context,
            std::vector<ParameterGroup> groups);

        /**
         * @struct OptimizerEntry
         * @brief One row of @ref K_OPTIMIZER_REGISTRY.
         */
        struct OptimizerEntry
        {
            /** @brief The "type" a configuration file spells. */
            std::string_view type;

            /** @brief What builds it. */
            OptimizerFactory make;
        };

        /**
         * @brief Builds a composite optimizer whose parts are rows of K_OPTIMIZER_REGISTRY.
         * @param attributes The keys make_composite() reads.
         * @param context What to call this optimizer in a diagnostic.
         * @param groups The groups the slots name by group_id; empty is one that changes nothing.
         * @return The optimizer, or the failure that refused its configuration.
         */
        [[nodiscard]] Result<std::unique_ptr<Optimizer>> make_composite_of_rows(
            ExecutionBackend& backend,
            std::vector<ParameterSlot> parameters,
            const Config::Value& attributes,
            std::string_view context,
            std::vector<ParameterGroup> groups = {}) noexcept;

        /** @brief Every optimizer a configuration file may name. */
        inline constexpr std::array<OptimizerEntry, 10> K_OPTIMIZER_REGISTRY = {
            OptimizerEntry{K_ADAMW_TYPE,     &make_adamw},
            OptimizerEntry{K_ADOPT_TYPE,     &make_adopt},
            OptimizerEntry{K_COMPOSITE_TYPE, &make_composite_of_rows},
            OptimizerEntry{K_LAMB_TYPE,      &make_lamb},
            OptimizerEntry{K_LION_TYPE,      &make_lion},
            OptimizerEntry{K_MUON_TYPE,      &make_muon},
            OptimizerEntry{K_MUSGD_TYPE,     &make_musgd},
            OptimizerEntry{K_SCHEDULE_FREE_ADAMW_TYPE, &make_schedule_free_adamw},
            OptimizerEntry{K_SCHEDULE_FREE_SGD_TYPE,   &make_schedule_free_sgd},
            OptimizerEntry{K_SGD_TYPE,       &make_sgd},
        };

        /**
         * @brief Builds the optimizer corresponding to the specified type key.
         * @param type Registry key identifying optimizer type.
         * @param groups The groups the slots name by group_id; empty is one that changes nothing.
         * @return Constructed optimizer instance, or a failure when its configuration is refused.
         */
        [[nodiscard]] Result<std::unique_ptr<Optimizer>> make_optimizer(
            ExecutionBackend& backend,
            std::string_view type,
            std::vector<ParameterSlot> parameters,
            const Config::Value& attributes,
            std::string_view context,
            std::vector<ParameterGroup> groups = {}) noexcept;

    } // namespace Optim
} // namespace SushiAI
