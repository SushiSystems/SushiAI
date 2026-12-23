/**************************************************************************/
/* loss_scale_feed.hpp                                                    */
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
 * @file loss_scale_feed.hpp
 * @brief Declares LossScaleFeed, which seeds a pass without an update with the loss scale.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/step_recorder.hpp>
#include <SushiAI/optim/optimizer.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @class LossScaleFeed
         * @brief Copies the scale of the optimizer's loss scaler before each replay of a plan
         *        that records no update, which would copy it otherwise.
         */
        class LossScaleFeed final : public Graph::StepRecorder
        {
            public:
                /** @brief Stores @p optimizer, whose scaler is read at every replay. */
                explicit LossScaleFeed(const Optim::Optimizer& optimizer) noexcept
                    : optimizer_(&optimizer)
                {

                }

                /** @brief Records no task. */
                [[nodiscard]] Result<std::size_t> record_into_step(
                    const Graph::StepRecording& recording) override;

                /** @brief Copies the scale of the attached scaler into its factor. */
                void before_replay() override;

            private:
                /// @brief The optimizer whose scaler holds the scale; not owned.
                const Optim::Optimizer* optimizer_;
        };
    } // namespace Train
} // namespace SushiAI
