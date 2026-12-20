/**************************************************************************/
/* weight_ema_section.hpp                                                 */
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
 * @file weight_ema_section.hpp
 * @brief Declares the reader of the "ema" value of a training file.
 * @author Mustafa Garip
 * @see modules/core/optim/README.md
 */

#pragma once

#include <optional>
#include <string_view>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/weight_ema.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names the value of a training file that states the weight average of a run. */
        inline constexpr std::string_view K_EMA_SECTION = "ema";

        /**
         * @brief Reads the "ema" value of a training file.
         * @param section Null, or an object of the keys "decay", "warmup_tau", "update_every",
         *                "swa_mode" and "swa_start_step".
         * @return The options it states, unset for a null section; InvalidDescription for
         *         another kind, an unknown key, a count below 0 or options
         *         check_ema_options() refuses.
         */
        [[nodiscard]] Result<std::optional<EMAOptions>> read_ema_section(
            const Config::Value& section) noexcept;
    } // namespace Optim
} // namespace SushiAI
