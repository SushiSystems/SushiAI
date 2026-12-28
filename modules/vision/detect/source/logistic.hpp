/**************************************************************************/
/* logistic.hpp                                                           */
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
 * @file logistic.hpp
 * @brief Defines the logistic of a logit, for this module alone.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#pragma once

#include <cmath>

namespace SushiAI::Vision::Detect::Detail
{
    /**
     * @brief Returns the logistic of a logit, a probability.
     * @tparam Real float or double.
     */
    template <typename Real>
    [[nodiscard]] Real logistic(Real logit) noexcept
    {
        return Real{1} / (Real{1} + std::exp(-logit));
    }
} // namespace SushiAI::Vision::Detect::Detail
