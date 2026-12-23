/**************************************************************************/
/* init_policy_reader.hpp                                                 */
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
 * @file init_policy_reader.hpp
 * @brief Declares the reader of the initialisation section of a training file.
 * @author Mustafa Garip
 */

#pragma once

#include <string_view>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/nn/init.hpp>

namespace SushiAI
{
    namespace NN
    {
        /**
         * @brief Returns the policy @p section states, and the default one when it is null.
         *
         * Keys, all optional: `family`, `nonlinearity`, `negative_slope`, `uniform`,
         * `zero_final_layer`, `deviation`, `residual_depth`, `zero_residual_norm` and
         * `head_prior_probability`.
         * @return InvalidDescription for an unknown key or name, or a value out of its range.
         */
        [[nodiscard]] Result<InitPolicy> read_init_policy(const Config::Value& section,
                                                          std::string_view context) noexcept;

    } // namespace NN
} // namespace SushiAI
