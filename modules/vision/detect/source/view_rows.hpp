/**************************************************************************/
/* view_rows.hpp                                                          */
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
 * @file view_rows.hpp
 * @brief Declares the reading of the `[n, 6]` rows of several views, shared by the mergers.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#pragma once

#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Detail
    {
        /** @brief Returns InvalidDescription unless every view holds whole rows of six values. */
        [[nodiscard]] Status check_view_rows(SushiRuntime::span<const std::vector<float>> views);

        /**
         * @brief Returns the rows of @p views that score above @p threshold, best first, ties in
         *        view order; each points into @p views.
         * @pre check_view_rows() passes.
         */
        [[nodiscard]] std::vector<const float*> list_view_rows(
            SushiRuntime::span<const std::vector<float>> views, float threshold);

    } // namespace Vision::Detect::Detail
} // namespace SushiAI
