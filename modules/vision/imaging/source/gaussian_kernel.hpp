/**************************************************************************/
/* gaussian_kernel.hpp                                                    */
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
 * @file gaussian_kernel.hpp
 * @brief Declares the normalised one-dimensional Gaussian kernel the smoothers share.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>

namespace SushiAI::Vision::Imaging::Detail
{
    /**
     * @brief Writes the weights of a Gaussian of @p sigma over radius ceil(3 sigma) into
     *        @p weights, reusing its capacity.
     * @pre @p sigma is above 0.
     */
    void gaussian_kernel(float sigma, std::vector<float>& weights);
} // namespace SushiAI::Vision::Imaging::Detail
