/**************************************************************************/
/* parameter_group_assigner.hpp                                           */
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
 * @file parameter_group_assigner.hpp
 * @brief Declares the interface that sorts the parameters of a model into optimizer groups.
 * @author Mustafa Garip
 * @see docs/design/TRAINING_ENGINE/OPTIMIZERS_AND_SCHEDULES.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/parameter_group.hpp>
#include <SushiAI/train/training_graph.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Holds the groups of a model and the group of each of its parameters. */
        struct GroupAssignment
        {
            /** @brief The groups, in the order an optimizer numbers them; never empty. */
            std::vector<Optim::ParameterGroup> groups;

            /** @brief The index into groups of each parameter, in the order of the bindings. */
            std::vector<std::uint32_t> group_of;
        };

        /**
         * @brief Checks that @p assignment covers @p parameter_count parameters with its groups.
         * @return InvalidDescription for no group, for another count of parameters, or for a
         *         parameter whose index names no group.
         */
        [[nodiscard]] Status check_group_assignment(const GroupAssignment& assignment,
                                                    std::size_t parameter_count) noexcept;

        /** @brief Sorts the parameters of a model into the groups an optimizer steps them by. */
        class ParameterGroupAssigner
        {
            public:
                /** @brief Destroys the assigner through its interface. */
                virtual ~ParameterGroupAssigner() = default;

                /**
                 * @brief Returns the groups and the group of each of @p bindings.
                 * @return An assignment check_group_assignment() accepts for the bindings, or
                 *         InvalidDescription for bindings the rule of the assigner cannot sort.
                 */
                [[nodiscard]] virtual Result<GroupAssignment> assign(
                    SushiRuntime::span<const ParameterBinding> bindings) const noexcept = 0;
        };

        /**
         * @brief Writes the group of each trainable binding into the slot bound from it.
         * @param slots The slots of @p bindings, in their order, as bind_parameters() returns.
         * @return The groups to build the optimizer of @p slots with, or the failure of the
         *         assigner or of check_group_assignment(); a failure leaves the slots alone.
         */
        [[nodiscard]] Result<std::vector<Optim::ParameterGroup>> assign_slot_groups(
            const ParameterGroupAssigner& assigner,
            SushiRuntime::span<const ParameterBinding> bindings,
            SushiRuntime::span<Optim::ParameterSlot> slots) noexcept;

    } // namespace Train
} // namespace SushiAI
