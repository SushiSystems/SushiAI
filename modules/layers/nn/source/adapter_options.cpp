/**************************************************************************/
/* adapter_options.cpp                                                    */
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
 * @file adapter_options.cpp
 * @brief Implements the scale and the checks of the adapter numbers.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/adapter_options.hpp>

#include <cmath>

namespace SushiAI
{
    namespace NN
    {
        double AdapterOptions::scale() const noexcept
        {
            const double width = static_cast<double>(rank);
            return alpha / (rank_stabilized ? std::sqrt(width) : width);
        }

        Status check_adapter_options(const AdapterOptions& options) noexcept
        {
            SA_FAIL_IF(options.rank < 1, StatusCode::InvalidDescription,
                       "an adapter needs a rank of at least 1; got {}", options.rank);
            SA_FAIL_IF(!(options.alpha > 0.0) || !std::isfinite(options.alpha),
                       StatusCode::InvalidDescription,
                       "an adapter needs a positive, finite alpha; got {}", options.alpha);
            SA_FAIL_IF(!(options.dropout >= 0.0 && options.dropout < 1.0),
                       StatusCode::InvalidDescription,
                       "an adapter needs a dropout in [0, 1); got {}", options.dropout);

            return Status();
        }

    } // namespace NN
} // namespace SushiAI
