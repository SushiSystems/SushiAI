/**************************************************************************/
/* parameter_group.hpp                                                    */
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
 * @file parameter_group.hpp
 * @brief Declares ParameterGroup, the step size and the weight decay a set of parameters shares.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /**
         * @struct ParameterGroup
         * @brief Holds what the parameters of one group change of their optimizer's update.
         */
        struct ParameterGroup
        {
            /** @brief Multiplies the optimizer's learning rate for the group; 1 keeps it. */
            double lr_scale = 1.0;

            /** @brief The weight decay of the group, read only while override_decay is set. */
            double weight_decay = 0.0;

            /** @brief Whether weight_decay replaces the optimizer's own weight decay. */
            bool override_decay = false;

            /** @brief Whether a slot of the group may decay; false decays none of them. */
            bool decays = true;

            /** @brief The update count at which the linear warmup of the rate begins. */
            std::uint64_t warmup_from_step = 0;

            /** @brief The updates the rate warms up over; 0 applies the full rate at once. */
            std::uint64_t warmup_steps = 0;

            /** @brief The rate the warmup starts from, an absolute step size. */
            double warmup_initial_lr = 0.0;

            /** @brief The momentum the warmup starts from; nothing keeps the optimizer's. */
            std::optional<double> warmup_momentum;

            /** @brief Multiplies the weight decay the group applies; 1 keeps it. */
            double decay_scale = 1.0;
        };

        /**
         * @brief Returns how far the warmup of @p group has come before an update.
         * @param step The updates applied before this one.
         * @return 1 with no warmup; else 0 before warmup_from_step, rising by 1 over
         *         warmup_steps updates.
         */
        [[nodiscard]] double warmup_factor(const ParameterGroup& group,
                                           std::uint64_t step) noexcept;

        /**
         * @brief Checks that @p group can scale an update.
         * @param index Names the group in the refusal.
         * @return Success, or InvalidDescription for a negative or non-finite lr_scale,
         *         weight_decay, warmup_initial_lr or decay_scale, or a warmup_momentum
         *         outside [0, 1).
         */
        [[nodiscard]] Status check_parameter_group(const ParameterGroup& group,
                                                   std::size_t index) noexcept;

        /**
         * @brief Returns the groups an optimizer holds for @p groups.
         * @return One group that changes nothing for an empty list, else @p groups; or the
         *         first refusal of check_parameter_group, or the failure of the allocation.
         */
        [[nodiscard]] Result<std::vector<ParameterGroup>> resolve_parameter_groups(
            std::vector<ParameterGroup> groups) noexcept;

    } // namespace Optim
} // namespace SushiAI
