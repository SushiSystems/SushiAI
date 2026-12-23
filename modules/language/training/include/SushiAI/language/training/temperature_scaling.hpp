/**************************************************************************/
/* temperature_scaling.hpp                                                */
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
 * @file temperature_scaling.hpp
 * @brief Names the temperature fitting of layers/train for language callers.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiAI/train/calibration.hpp>

namespace SushiAI::Language::Training
{
    /** @brief Names Train::K_MAX_TEMPERATURE, which new code calls instead. */
    using SushiAI::Train::K_MAX_TEMPERATURE;
    /** @brief Names Train::K_MIN_TEMPERATURE, which new code calls instead. */
    using SushiAI::Train::K_MIN_TEMPERATURE;
    /** @brief Names Train::K_TEMPERATURE_LOG_TOLERANCE, which new code calls instead. */
    using SushiAI::Train::K_TEMPERATURE_LOG_TOLERANCE;
    /** @brief Names Train::fit_temperature, which new code calls instead. */
    using SushiAI::Train::fit_temperature;
    /** @brief Names Train::mean_negative_log_likelihood, which new code calls instead. */
    using SushiAI::Train::mean_negative_log_likelihood;
} // namespace SushiAI::Language::Training
