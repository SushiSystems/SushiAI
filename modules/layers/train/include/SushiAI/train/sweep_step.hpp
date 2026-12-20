/**************************************************************************/
/* sweep_step.hpp                                                         */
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
 * @file sweep_step.hpp
 * @brief Declares the interface of what runs one step of a range test.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiAI/failure/result.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @class SweepStep
         * @brief Runs one update of a range test and returns its loss.
         */
        class SweepStep
        {
            public:
                virtual ~SweepStep() = default;

                /**
                 * @brief Runs the next update with the learning rate @p rate.
                 * @param rate Positive and finite.
                 * @return The loss the update measured, or the failure of the step.
                 */
                [[nodiscard]] virtual Result<double> run(double rate) noexcept = 0;
        };
    } // namespace Train
} // namespace SushiAI
