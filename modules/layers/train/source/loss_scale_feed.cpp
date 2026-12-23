/**************************************************************************/
/* loss_scale_feed.cpp                                                    */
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
 * @file loss_scale_feed.cpp
 * @brief Implements LossScaleFeed, which seeds a pass without an update with the loss scale.
 * @author Mustafa Garip
 */

#include "loss_scale_feed.hpp"

#include <SushiAI/graph/step_recording.hpp>
#include <SushiAI/optim/loss_scaler.hpp>

namespace SushiAI
{
    namespace Train
    {
        Result<std::size_t> LossScaleFeed::record_into_step(const Graph::StepRecording&)
        {
            return std::size_t{0};
        }

        void LossScaleFeed::before_replay()
        {
            Optim::LossScaler* const scaler = optimizer_->loss_scaler();
            if (scaler != nullptr)
                scaler->before_replay();
        }
    } // namespace Train
} // namespace SushiAI
