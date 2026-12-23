/**************************************************************************/
/* staged_family.hpp                                                      */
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
 * @file staged_family.hpp
 * @brief Declares StagedFamily, the part of a DetectionFamily every detection step answers.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiAI/data/input.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>

#include "detection_run.hpp"

namespace SushiAI
{
    namespace Vision::Training
    {
        class DetectionStep;
    } // namespace Vision::Training

    namespace Apps
    {
        /**
         * @class StagedFamily
         * @brief Answers a run's update, counters, input and compile count from a step.
         */
        class StagedFamily : public DetectionFamily
        {
            public:
                /**
                 * @brief Binds @p step, which the derived family owns.
                 * @param part Names the part before the host stage, "heads" or "ports".
                 */
                StagedFamily(Vision::Training::DetectionStep& step, const char* part) noexcept
                    : step_(step), part_(part)
                {

                }

                /** @brief Returns the input of the step. */
                [[nodiscard]] Result<Data::InputDescription> input_description() const override;

                /** @brief Applies the update of an accumulating step. */
                [[nodiscard]] Status apply_update() override;

                /** @brief Returns the run count of the step. */
                [[nodiscard]] std::size_t run_count() const noexcept override;

                /** @brief Sets the run count of the step. */
                [[nodiscard]] Status restore_run_count(std::size_t count) override;

                /** @brief Returns the compiles of the update, checking the part before it. */
                [[nodiscard]] Result<std::size_t> compile_count() const override;

            private:
                /// @brief The step of the derived family.
                Vision::Training::DetectionStep& step_;

                /// @brief The name of the part before the host stage.
                const char* part_;
        };
    } // namespace Apps
} // namespace SushiAI
