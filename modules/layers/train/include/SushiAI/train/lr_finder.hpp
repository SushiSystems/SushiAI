/**************************************************************************/
/* lr_finder.hpp                                                          */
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
 * @file lr_finder.hpp
 * @brief Declares the range test of a learning rate: the sweep, and the finder that undoes it.
 * @author Mustafa Garip
 * @see docs/design/TRAINING_ENGINE/LIFECYCLE_AND_STABILITY.md
 */

#pragma once

#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/loss_curve.hpp>
#include <SushiAI/train/rate_sweep.hpp>

namespace SushiAI
{
    namespace Optim
    {
        class Optimizer;
        class RunStateKeeper;
    } // namespace Optim

    namespace Train
    {
        class SweepStep;

        /** @brief Holds what a range test measured. */
        struct SweepCurve
        {
            std::vector<SweepPoint> points; /**< One per step that measured a finite loss. */
            bool ended_early = false;       /**< Whether the loss ended the sweep. */
        };

        /**
         * @brief Runs @p step at the rate of each step of @p options and records the loss.
         *
         * The sweep ends early at a loss that is not finite, which is no point, and behind a
         * point whose smoothed loss exceeds options.stop_factor times a positive lowest one.
         * @return The curve, InvalidDescription for options check_rate_sweep() refuses, or the
         *         failure of a step.
         */
        [[nodiscard]] Result<SweepCurve> sweep_rates(const RateSweepOptions& options,
                                                     SweepStep& step) noexcept;

        /**
         * @class LRFinder
         * @brief Runs a range test and puts back the weights, the run state and the rate it
         *        changed.
         *
         * The run count of a compiled step the sweep ran is not put back.
         */
        class LRFinder final
        {
            public:
                /**
                 * @brief Builds a finder with @p options.
                 * @return The finder, or InvalidDescription as check_rate_sweep() returns it.
                 */
                [[nodiscard]] static Result<LRFinder> make(
                    const RateSweepOptions& options) noexcept;

                /**
                 * @brief Sweeps the rate over @p step, then restores @p state, the run state
                 *        of @p optimizer and of @p keepers, and the rate of @p optimizer.
                 * @param optimizer The optimizer @p step sets its rate on.
                 * @param state The parameters and the buffers of the model, which a step writes.
                 * @param keepers Others whose run state a step moves; none is null.
                 * @return The curve; the failure of a copy, of a step, or of the restore.
                 */
                [[nodiscard]] Result<SweepCurve> run(
                    Optim::Optimizer& optimizer, SweepStep& step,
                    SushiRuntime::span<const SushiBLAS::Tensor> state,
                    SushiRuntime::span<Optim::RunStateKeeper* const> keepers) const noexcept;

                /** @brief Returns the options make() checked. */
                [[nodiscard]] const RateSweepOptions& options() const noexcept
                {
                    return options_;
                }

            private:
                /** @brief Keeps the options make() checked. */
                explicit LRFinder(const RateSweepOptions& options) noexcept;

                RateSweepOptions options_; /**< The rates of the sweep and when it ends. */
        };
    } // namespace Train
} // namespace SushiAI
