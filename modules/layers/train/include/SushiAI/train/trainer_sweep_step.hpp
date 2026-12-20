/**************************************************************************/
/* trainer_sweep_step.hpp                                                 */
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
 * @file trainer_sweep_step.hpp
 * @brief Declares the step of a range test that a Trainer runs over the batches of a dataset.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiAI/data/dataset.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/sweep_step.hpp>

namespace SushiAI
{
    namespace Optim
    {
        class Optimizer;
    } // namespace Optim

    namespace Train
    {
        class Trainer;

        /**
         * @class TrainerSweepStep
         * @brief Runs each step of a range test as one update of a Trainer at a rate it sets
         *        on the optimizer, over the batches of a dataset in order and from the first
         *        again behind the last.
         */
        class TrainerSweepStep final : public SweepStep
        {
            public:
                /**
                 * @brief Builds the step over the three, which outlive it.
                 * @param optimizer The optimizer @p trainer steps.
                 * @return The step, or InvalidDescription for a dataset without batches.
                 */
                [[nodiscard]] static Result<TrainerSweepStep> make(
                    Trainer& trainer, Optim::Optimizer& optimizer,
                    const Data::Dataset& dataset) noexcept;

                /**
                 * @brief Sets @p rate on the optimizer and runs the batches of the next update:
                 *        one, or the accumulation_steps of the trainer and then its update.
                 * @return The mean loss of those batches, or the failure of a read, of a step
                 *         or of the update.
                 */
                [[nodiscard]] Result<double> run(double rate) noexcept override;

            private:
                /** @brief Holds the three the step runs over. */
                TrainerSweepStep(Trainer& trainer, Optim::Optimizer& optimizer,
                                 const Data::Dataset& dataset) noexcept;

                Trainer* trainer_;             /**< What runs a batch. */
                Optim::Optimizer* optimizer_;  /**< Whose rate a step sets. */
                const Data::Dataset* dataset_; /**< Where the batches come from. */
                Data::Batch batch_;            /**< The batch every read fills. */
                std::size_t next_ = 0;         /**< The batches read so far. */
        };
    } // namespace Train
} // namespace SushiAI
