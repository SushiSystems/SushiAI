/**************************************************************************/
/* run_state.hpp                                                          */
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
 * @file run_state.hpp
 * @brief Declares what an optimizer keeps across updates, as named tensors and scalars.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <variant>
#include <vector>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names the scalar that counts the updates an optimizer has applied. */
        inline constexpr std::string_view K_STEP_COUNT_STATE = "step_count";

        /** @brief Names the scalar that holds the scale of an attached loss scaler. */
        inline constexpr std::string_view K_LOSS_SCALE_STATE = "loss_scale";

        /** @brief Names the scalar that counts the clean steps since the scale last moved. */
        inline constexpr std::string_view K_LOSS_SCALE_GOOD_STEPS_STATE = "loss_scale.good_steps";

        /** @brief Holds what follows a parameter's name in the name of its momentum buffer. */
        inline constexpr std::string_view K_MOMENTUM_ROLE = ".momentum";

        /** @brief Holds what follows a parameter's name in the name of its Muon momentum. */
        inline constexpr std::string_view K_MUON_MOMENTUM_ROLE = ".muon_momentum";

        /** @brief Holds what follows a parameter's name in the name of its first moment. */
        inline constexpr std::string_view K_FIRST_MOMENT_ROLE = ".first_moment";

        /** @brief Holds what follows a parameter's name in the name of its second moment. */
        inline constexpr std::string_view K_SECOND_MOMENT_ROLE = ".second_moment";

        /** @brief Names the tensor of a Schedule-Free optimizer's z - y, behind a slot name. */
        inline constexpr std::string_view K_SCHEDULE_FREE_OFFSET_ROLE = ".schedule_free_offset";

        /** @brief Names the summed averaging weights of a Schedule-Free optimizer. */
        inline constexpr std::string_view K_SCHEDULE_FREE_WEIGHT_SUM_STATE =
            "schedule_free.weight_sum";

        /** @brief Names the largest rate a Schedule-Free optimizer has stepped with. */
        inline constexpr std::string_view K_SCHEDULE_FREE_RATE_MAXIMUM_STATE =
            "schedule_free.rate_maximum";

        /**
         * @struct StateTensor
         * @brief Holds one state tensor of an optimizer under its name.
         */
        struct StateTensor
        {
            /** @brief Holds the parameter's name and a role, such as "0.weight.momentum". */
            std::string name;

            /** @brief Shares the optimizer's own storage; a write through it restores it. */
            SushiBLAS::Tensor tensor;
        };

        /**
         * @struct StateScalar
         * @brief Holds one scalar of an optimizer's run state under its name.
         */
        struct StateScalar
        {
            /** @brief Holds the name, such as @ref K_STEP_COUNT_STATE. */
            std::string name;

            /** @brief Holds a count or a real number; the name fixes which. */
            std::variant<std::uint64_t, double> value;
        };

        /**
         * @struct RunState
         * @brief Holds everything an optimizer keeps across updates that its options omit.
         */
        struct RunState
        {
            /** @brief Holds the state tensors, in slot order and then in role order. */
            std::vector<StateTensor> tensors;

            /** @brief Holds the scalars; the step count is first. */
            std::vector<StateScalar> scalars;
        };

        /** @brief Returns the entry of @p scalars called @p name, or null. */
        [[nodiscard]] const StateScalar* find_scalar(
            SushiRuntime::span<const StateScalar> scalars, std::string_view name) noexcept;

        /**
         * @brief Refuses run state that an optimizer of another type wrote.
         * @param owner The type name the run state carries.
         * @param type The type name of the optimizer that restores it.
         * @return Incompatible, naming both, unless they are equal.
         */
        [[nodiscard]] Status check_state_owner(std::string_view owner,
                                               std::string_view type) noexcept;

        /**
         * @brief Checks that @p given lists the scalars of @p kept, strictly in both directions.
         * @param kept The scalars the optimizer of type @p type lists.
         * @param given The scalars a saved run state holds, in any order.
         * @param type The type name of the optimizer, for the refusal.
         * @return Incompatible, naming the scalar, for one that is surplus, repeated, of the
         *         other kind or missing.
         */
        [[nodiscard]] Status check_scalar_list(SushiRuntime::span<const StateScalar> kept,
                                               SushiRuntime::span<const StateScalar> given,
                                               std::string_view type) noexcept;

    } // namespace Optim
} // namespace SushiAI
