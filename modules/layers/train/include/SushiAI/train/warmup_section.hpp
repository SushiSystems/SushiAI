/**************************************************************************/
/* warmup_section.hpp                                                     */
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
 * @file warmup_section.hpp
 * @brief Declares the reader of the "warmup" value of a training file and its application.
 * @author Mustafa Garip
 * @see modules/layers/train/README.md
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/parameter_group.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names the value of a training file that states the warmup of a run. */
        inline constexpr std::string_view K_WARMUP_SECTION = "warmup";

        /** @brief Holds what the "warmup" of a training file states. */
        struct WarmupOptions
        {
            double epochs = 0.0;            /**< Epochs the rate and the momentum ramp over. */
            std::int64_t min_updates = 0;   /**< The least updates the ramp lasts. */
            std::optional<double> momentum; /**< The momentum the ramp starts from. */
        };

        /**
         * @brief Reads the "warmup" value of a training file.
         * @param section Null, or an object of "epochs", "min_updates" and "momentum".
         * @return The options, unset for a null section; InvalidDescription for another kind,
         *         an unknown key, a negative count, a momentum outside [0, 1) or a warmup of
         *         no epoch and no update.
         */
        [[nodiscard]] Result<std::optional<WarmupOptions>> read_warmup_section(
            const Config::Value& section) noexcept;

        /**
         * @brief Returns the updates the warmup of @p options lasts.
         * @return The epochs rounded to updates, or min_updates when that is more.
         */
        [[nodiscard]] std::uint64_t warmup_updates(const WarmupOptions& options,
                                                   std::uint64_t updates_per_epoch) noexcept;

        /**
         * @brief Ramps every group of @p groups from the first update of the run.
         * @param warmup Unset leaves the groups as they are.
         * @return Success; InvalidDescription for a group with a warmup_initial_lr and no
         *         warmup to leave it.
         */
        [[nodiscard]] Status apply_warmup(const std::optional<WarmupOptions>& warmup,
                                          std::uint64_t updates_per_epoch,
                                          std::vector<Optim::ParameterGroup>& groups) noexcept;
    } // namespace Train
} // namespace SushiAI
