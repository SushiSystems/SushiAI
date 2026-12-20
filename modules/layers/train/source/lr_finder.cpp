/**************************************************************************/
/* lr_finder.cpp                                                          */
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
 * @file lr_finder.cpp
 * @brief Sweeps a learning rate over training steps and restores what the sweep changed.
 * @author Mustafa Garip
 */

#include <SushiAI/train/lr_finder.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/run_state_keeper.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/run_state_snapshot.hpp>
#include <SushiAI/train/sweep_step.hpp>
#include <SushiAI/train/tensor_snapshot.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /**
             * @brief Copies the run state of @p optimizer and of every one of @p keepers.
             * @return The copies, the optimizer's first, or the first failure of one.
             */
            [[nodiscard]] Result<std::vector<RunStateSnapshot>> take_run_state(
                Optim::Optimizer& optimizer,
                SushiRuntime::span<Optim::RunStateKeeper* const> keepers) noexcept
            {
                std::vector<RunStateSnapshot> kept;

                SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
                {
                    kept.reserve(keepers.size() + 1);
                    SA_TRY_ASSIGN(RunStateSnapshot own, RunStateSnapshot::take(optimizer));
                    kept.push_back(std::move(own));

                    for (Optim::RunStateKeeper* const keeper : keepers)
                    {
                        SA_FATAL_IF(keeper == nullptr,
                                    "A range test was given a null run state keeper");
                        SA_TRY_ASSIGN(RunStateSnapshot other, RunStateSnapshot::take(*keeper));
                        kept.push_back(std::move(other));
                    }

                    return Status();
                }));

                return std::move(kept);
            }

            /**
             * @brief Writes @p weights and every one of @p kept back, each even when one
             *        before it failed.
             * @return Success, or the first failure.
             */
            [[nodiscard]] Status restore_all(const TensorSnapshot& weights,
                                             const std::vector<RunStateSnapshot>& kept) noexcept
            {
                Status first = weights.restore();

                for (const RunStateSnapshot& snapshot : kept)
                {
                    Status restored = snapshot.restore();

                    if (first.is_ok())
                        first = std::move(restored);
                }

                return first;
            }
        } // namespace

        Result<SweepCurve> sweep_rates(const RateSweepOptions& options, SweepStep& step) noexcept
        {
            SA_TRY(check_rate_sweep(options));

            SweepCurve curve;

            SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
            {
                curve.points.reserve(static_cast<std::size_t>(options.steps));
                return Status();
            }));

            LossSmoother smoother(options.smoothing);
            double lowest = std::numeric_limits<double>::infinity();

            for (std::int64_t index = 0; index < options.steps; ++index)
            {
                const double rate = sweep_rate_at(options, index);
                SA_TRY_ASSIGN(const double loss, step.run(rate));

                if (!std::isfinite(loss))
                {
                    curve.ended_early = true;
                    break;
                }

                const double smoothed = smoother.add(loss);

                // The reserve above holds every point, so this never allocates.
                curve.points.push_back(SweepPoint{rate, loss, smoothed});
                lowest = std::min(lowest, smoothed);

                if (lowest > 0.0 && smoothed > options.stop_factor * lowest)
                {
                    curve.ended_early = true;
                    break;
                }
            }

            return std::move(curve);
        }

        LRFinder::LRFinder(const RateSweepOptions& options) noexcept : options_(options)
        {

        }

        Result<LRFinder> LRFinder::make(const RateSweepOptions& options) noexcept
        {
            SA_TRY(check_rate_sweep(options));

            return LRFinder(options);
        }

        Result<SweepCurve> LRFinder::run(
            Optim::Optimizer& optimizer, SweepStep& step,
            SushiRuntime::span<const SushiBLAS::Tensor> state,
            SushiRuntime::span<Optim::RunStateKeeper* const> keepers) const noexcept
        {
            SA_TRY_ASSIGN(const TensorSnapshot weights, TensorSnapshot::take(state));
            SA_TRY_ASSIGN(const std::vector<RunStateSnapshot> kept,
                          take_run_state(optimizer, keepers));
            const double rate = optimizer.learning_rate();

            Result<SweepCurve> curve = sweep_rates(options_, step);

            // What the sweep changed is put back whether or not a step of it failed.
            optimizer.set_learning_rate(rate);
            const Status restored = restore_all(weights, kept);

            SA_TRY(curve.status());
            SA_TRY(restored);

            return std::move(curve).value();
        }
    } // namespace Train
} // namespace SushiAI
