/**************************************************************************/
/* loss_scale_section.hpp                                                 */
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
 * @file loss_scale_section.hpp
 * @brief Declares the reader of the "loss_scaling" member of a training file's precision.
 * @author Mustafa Garip
 */

#pragma once

#include <optional>
#include <string_view>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/loss_scaler.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names the member of "precision" that states the loss scaling of a run. */
        inline constexpr std::string_view K_LOSS_SCALING_SECTION = "precision 'loss_scaling'";

        /**
         * @brief Reads the "loss_scaling" member of the "precision" value of a training file.
         * @param section Null, a boolean, or an object of the options LossScaleOptions names.
         * @param narrows Whether the run narrows an operation; a null section scales the loss
         *                of exactly such a run.
         * @return The scaler's options, unset for a run that scales no loss; InvalidDescription
         *         for another kind, an unknown key or options LossScaleState::make refuses.
         */
        [[nodiscard]] Result<std::optional<LossScaleOptions>> read_loss_scaling(
            const Config::Value& section, bool narrows) noexcept;

    } // namespace Optim
} // namespace SushiAI
