/**************************************************************************/
/* transformer_attributes.cpp                                             */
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
 * @file transformer_attributes.cpp
 * @brief Implements the readers and fills the transformer and ConvNeXt rows share.
 * @author Mustafa Garip
 */

#include "transformer_attributes.hpp"

#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/node_attributes.hpp>

namespace SushiAI
{
    namespace Vision::Blocks
    {
        namespace Detail
        {
            NN::ParameterInit projection_init(bool residual) noexcept
            {
                NN::ParameterInit init =
                    NN::ParameterInit::truncated_normal(K_PROJECTION_DEVIATION);
                init.residual_output = residual;

                return init;
            }

            Result<TokenNormKind> read_norm_kind(const Config::Value& attributes,
                                                 std::string_view context)
            {
                SA_TRY_ASSIGN(const std::string name,
                              NN::Detail::read_name_or(attributes, K_NORM_KEY, context,
                                                       "layer_norm"));
                if (name == "layer_norm")
                    return TokenNormKind::Layer;

                SA_FAIL_IF(name != "rms_norm", StatusCode::InvalidDescription,
                           "{} '{}' is \"layer_norm\" or \"rms_norm\"; got \"{}\"", context,
                           K_NORM_KEY, name);

                return TokenNormKind::Rms;
            }

            Result<double> read_drop_rate(const Config::Value& attributes,
                                          std::string_view context)
            {
                SA_TRY_ASSIGN(const double rate,
                              NN::Detail::read_real_or(attributes, K_DROP_PATH_KEY, context, 0.0));
                SA_FAIL_IF(!(rate >= 0.0 && rate < 1.0), StatusCode::InvalidDescription,
                           "{} '{}' must be in [0, 1), but it is {}", context, K_DROP_PATH_KEY,
                           rate);

                return rate;
            }
        } // namespace Detail
    } // namespace Vision::Blocks
} // namespace SushiAI
