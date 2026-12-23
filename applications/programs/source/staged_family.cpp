/**************************************************************************/
/* staged_family.cpp                                                      */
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
 * @file staged_family.cpp
 * @brief Implements the answers of StagedFamily from its DetectionStep.
 * @author Mustafa Garip
 */

#include "staged_family.hpp"

#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/train/staged_batch_step.hpp>
#include <SushiAI/vision/training/detection_step.hpp>

namespace SushiAI
{
    namespace Apps
    {
        Result<Data::InputDescription> StagedFamily::input_description() const
        {
            return step_.input_description();
        }

        Status StagedFamily::apply_update()
        {
            return step_.apply_update();
        }

        std::size_t StagedFamily::run_count() const noexcept
        {
            return step_.run_count();
        }

        Status StagedFamily::restore_run_count(std::size_t count)
        {
            return step_.restore_run_count(count);
        }

        Result<std::size_t> StagedFamily::compile_count() const
        {
            const std::size_t forward = step_.training().lead()->compile_count();
            SA_FAIL_IF(forward != 1, StatusCode::InvalidDescription,
                       "the part of the step before its {} was compiled {} times", part_,
                       forward);

            return step_.training().step().compile_count();
        }
    } // namespace Apps
} // namespace SushiAI
