/**************************************************************************/
/* trainer_sweep_step.cpp                                                 */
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
 * @file trainer_sweep_step.cpp
 * @brief Runs the steps of a range test through a Trainer.
 * @author Mustafa Garip
 */

#include <SushiAI/train/trainer_sweep_step.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/data/epoch.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/train/trainer.hpp>

namespace SushiAI
{
    namespace Train
    {
        TrainerSweepStep::TrainerSweepStep(Trainer& trainer, Optim::Optimizer& optimizer,
                                           const Data::Dataset& dataset) noexcept
            : trainer_(&trainer), optimizer_(&optimizer), dataset_(&dataset)
        {

        }

        Result<TrainerSweepStep> TrainerSweepStep::make(Trainer& trainer,
                                                        Optim::Optimizer& optimizer,
                                                        const Data::Dataset& dataset) noexcept
        {
            SA_FAIL_IF(dataset.batch_count() == 0, StatusCode::InvalidDescription,
                       "A range test reads batches, and the dataset '{}' holds none",
                       dataset.name());

            return TrainerSweepStep(trainer, optimizer, dataset);
        }

        Result<double> TrainerSweepStep::run(double rate) noexcept
        {
            optimizer_->set_learning_rate(rate);

            const std::size_t batches = dataset_->batch_count();
            const std::size_t per_update = std::max<std::size_t>(
                trainer_->options().accumulation_steps, 1);
            double total = 0.0;

            for (std::size_t taken = 0; taken < per_update; ++taken)
            {
                const std::size_t index = next_ % batches;

                if (index == 0)
                    Data::begin_epoch(*dataset_, static_cast<std::int64_t>(next_ / batches));

                SA_TRY(dataset_->read(index, batch_));
                SA_TRY_ASSIGN(const StepMetrics metrics, trainer_->run_step(batch_));
                total += metrics.loss;
                ++next_;
            }

            // A trainer of one batch per update applied it in the step above.
            if (trainer_->pending_batches() != 0)
                SA_TRY(trainer_->apply_update());

            return total / static_cast<double>(per_update);
        }
    } // namespace Train
} // namespace SushiAI
