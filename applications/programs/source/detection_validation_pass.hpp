/**************************************************************************/
/* detection_validation_pass.hpp                                          */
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
 * @file detection_validation_pass.hpp
 * @brief Declares the validation forms of the detection runs, which report mAP.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "The life of a run".
 */

#pragma once

#include "validation_form.hpp"

namespace SushiAI
{
    namespace Apps
    {
        /** @brief Returns the form of an anchor run: decoded boxes scored as mAP. */
        [[nodiscard]] ValidationForm anchor_validation_form() noexcept;

        /** @brief Returns the form of an anchor-free run: decoded boxes scored as mAP. */
        [[nodiscard]] ValidationForm free_validation_form() noexcept;

        /** @brief Returns the form of a YOLOX run: decoded boxes scored as mAP. */
        [[nodiscard]] ValidationForm yolox_validation_form() noexcept;
    } // namespace Apps
} // namespace SushiAI
