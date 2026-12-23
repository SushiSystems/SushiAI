/**************************************************************************/
/* fake_quant_options.cpp                                                 */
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
 * @file fake_quant_options.cpp
 * @brief Checks the numbers of a fake quantised layer.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/fake_quant_options.hpp>

namespace SushiAI
{
    namespace NN
    {
        Status check_fake_quant_options(const FakeQuantOptions& options) noexcept
        {
            SA_FAIL_IF(options.weight_bits < 2 || options.weight_bits > 8,
                       StatusCode::InvalidDescription,
                       "fake quantisation needs 2 to 8 weight bits; got {}", options.weight_bits);
            SA_FAIL_IF(options.activation_bits != 0 &&
                           (options.activation_bits < 2 || options.activation_bits > 8),
                       StatusCode::InvalidDescription,
                       "fake quantisation needs 2 to 8 activation bits, or 0 for none; got {}",
                       options.activation_bits);

            return Status();
        }
    } // namespace NN
} // namespace SushiAI
