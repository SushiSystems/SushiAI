/**************************************************************************/
/* transformer_attributes.hpp                                             */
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
 * @file transformer_attributes.hpp
 * @brief Declares the readers and fills the transformer and ConvNeXt rows share.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <string_view>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/vision/blocks/token_norm.hpp>

namespace SushiAI
{
    namespace Vision::Blocks
    {
        namespace Detail
        {
            /** @brief Names the key of a row's normalisation, "layer_norm" or "rms_norm". */
            inline constexpr std::string_view K_NORM_KEY = "norm";

            /** @brief Names the key of a row's starting LayerScale gain. */
            inline constexpr std::string_view K_LAYER_SCALE_KEY = "layer_scale";

            /** @brief Names the key of a row's stochastic-depth rate. */
            inline constexpr std::string_view K_DROP_PATH_KEY = "drop_path";

            /** @brief Names the key of a row's register-token count. */
            inline constexpr std::string_view K_REGISTERS_KEY = "registers";

            /** @brief Holds the deviation of the truncated normal the projections start from. */
            inline constexpr double K_PROJECTION_DEVIATION = 0.02;

            /** @brief Returns that fill, marked as a residual projection when @p residual. */
            [[nodiscard]] NN::ParameterInit projection_init(bool residual) noexcept;

            /** @brief Reads K_NORM_KEY; InvalidDescription for a name of no normalisation. */
            [[nodiscard]] Result<TokenNormKind> read_norm_kind(const Config::Value& attributes,
                                                               std::string_view context);

            /** @brief Reads K_DROP_PATH_KEY, 0 when absent; InvalidDescription outside [0, 1). */
            [[nodiscard]] Result<double> read_drop_rate(const Config::Value& attributes,
                                                        std::string_view context);
        } // namespace Detail
    } // namespace Vision::Blocks
} // namespace SushiAI
