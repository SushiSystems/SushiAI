/**************************************************************************/
/* calibration_error.hpp                                                  */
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
 * @file calibration_error.hpp
 * @brief Names the calibration error of layers/train for language callers.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiAI/train/calibration.hpp>

namespace SushiAI::Language::Training
{
    /** @brief Names Train::K_CALIBRATION_BINS, which new code calls instead. */
    using SushiAI::Train::K_CALIBRATION_BINS;
    /** @brief Names Train::expected_calibration_error, which new code calls instead. */
    using SushiAI::Train::expected_calibration_error;
} // namespace SushiAI::Language::Training
