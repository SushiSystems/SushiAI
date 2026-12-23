/**************************************************************************/
/* parameter_group.cpp                                                    */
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
 * @file parameter_group.cpp
 * @brief Implements the checks of a ParameterGroup and the default group of an optimizer.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/parameter_group.hpp>

#include <cmath>
#include <utility>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Optim
    {
        double warmup_factor(const ParameterGroup& group, std::uint64_t step) noexcept
        {
            if (group.warmup_steps == 0)
                return 1.0;

            if (step < group.warmup_from_step)
                return 0.0;

            // The first update of the warmup already moves, by one warmup_steps-th.
            const std::uint64_t done = step - group.warmup_from_step + 1;
            if (done >= group.warmup_steps)
                return 1.0;

            return static_cast<double>(done) / static_cast<double>(group.warmup_steps);
        }

        Status check_parameter_group(const ParameterGroup& group, std::size_t index) noexcept
        {
            // Each comparison is false for a NaN, which is refused with the negative values.
            SA_FAIL_IF(!(group.lr_scale >= 0.0) || !std::isfinite(group.lr_scale),
                       StatusCode::InvalidDescription,
                       "Parameter group {} has an lr_scale of {}, which is negative or not "
                       "finite",
                       index, group.lr_scale);
            SA_FAIL_IF(!(group.weight_decay >= 0.0) || !std::isfinite(group.weight_decay),
                       StatusCode::InvalidDescription,
                       "Parameter group {} has a weight_decay of {}, which is negative or not "
                       "finite",
                       index, group.weight_decay);
            SA_FAIL_IF(!(group.warmup_initial_lr >= 0.0)
                           || !std::isfinite(group.warmup_initial_lr),
                       StatusCode::InvalidDescription,
                       "Parameter group {} has a warmup_initial_lr of {}, which is negative "
                       "or not finite",
                       index, group.warmup_initial_lr);
            SA_FAIL_IF(group.warmup_momentum
                           && !(*group.warmup_momentum >= 0.0 && *group.warmup_momentum < 1.0),
                       StatusCode::InvalidDescription,
                       "Parameter group {} has a warmup_momentum of {}, which lies outside "
                       "[0, 1)",
                       index, group.warmup_momentum.value_or(0.0));
            SA_FAIL_IF(!(group.decay_scale >= 0.0) || !std::isfinite(group.decay_scale),
                       StatusCode::InvalidDescription,
                       "Parameter group {} has a decay_scale of {}, which is negative or not "
                       "finite",
                       index, group.decay_scale);
            return Status();
        }

        Result<std::vector<ParameterGroup>> resolve_parameter_groups(
            std::vector<ParameterGroup> groups) noexcept
        {
            for (std::size_t index = 0; index < groups.size(); ++index)
            {
                SA_TRY(check_parameter_group(groups[index], index));
            }

            if (!groups.empty())
                return Result<std::vector<ParameterGroup>>(std::move(groups));

            return Detail::guard_value(Detail::SeamPhase::Allocate, []()
            {
                return std::vector<ParameterGroup>(1);
            });
        }

    } // namespace Optim
} // namespace SushiAI
