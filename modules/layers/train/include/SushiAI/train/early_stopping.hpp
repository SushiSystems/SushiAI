/**************************************************************************/
/* early_stopping.hpp                                                     */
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
 * @file early_stopping.hpp
 * @brief Declares the counter that ends a run whose watched metric has stopped getting better.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/optim/run_state_keeper.hpp>
#include <SushiAI/train/metric_goal.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names the training-file key that asks for an EarlyStopping. */
        inline constexpr std::string_view K_EARLY_STOPPING_KEY = "early_stopping";

        /** @brief Names the scalar that holds the best value an EarlyStopping has seen. */
        inline constexpr std::string_view K_EARLY_STOPPING_BEST_STATE = "early_stopping.best";

        /** @brief Names the scalar that counts the observations since that best value. */
        inline constexpr std::string_view K_EARLY_STOPPING_STALE_STATE = "early_stopping.stale";

        /** @brief Names the scalar that counts every observation an EarlyStopping has taken. */
        inline constexpr std::string_view K_EARLY_STOPPING_SEEN_STATE = "early_stopping.seen";

        /** @brief States when an EarlyStopping ends a run. */
        struct EarlyStoppingOptions
        {
            MetricGoal goal = MetricGoal::Minimise; /**< Which way the metric gets better. */
            std::int64_t patience = 10; /**< Observations without a better value that end it. */
            double min_delta = 0.0;     /**< What a value must beat the best by to count. */
        };

        /**
         * @class EarlyStopping
         * @brief Counts the observations of one metric since its best value and says when a
         *        run has waited long enough; a run checkpoint keeps its three scalars.
         */
        class EarlyStopping final : public Optim::RunStateKeeper
        {
            public:
                /**
                 * @brief Builds the counter.
                 * @return InvalidDescription for a patience below 1 or a min_delta that is
                 *         negative or not finite.
                 */
                [[nodiscard]] static Result<std::unique_ptr<EarlyStopping>> make(
                    const EarlyStoppingOptions& options) noexcept;

                /**
                 * @brief Takes the value of one observation.
                 * @return Whether it is the best so far; a value that is not finite never is.
                 */
                bool observe(double value) noexcept;

                /** @brief Returns whether patience observations have passed without a best. */
                [[nodiscard]] bool should_stop() const noexcept;

                /** @brief Returns the best value seen, or nothing before the first finite one. */
                [[nodiscard]] std::optional<double> best() const noexcept;

                /** @brief Returns how many observations have passed since the best value. */
                [[nodiscard]] std::int64_t stale() const noexcept;

                /** @brief Appends the best value, the stale count and the observation count. */
                [[nodiscard]] Status append_run_state(Optim::RunState& state) noexcept override;

                /** @brief Takes the three scalars back; Incompatible names a missing one. */
                [[nodiscard]] Status restore_run_scalars(
                    SushiRuntime::span<const Optim::StateScalar> scalars) noexcept override;

            private:
                /** @brief Keeps the options make() checked. */
                explicit EarlyStopping(const EarlyStoppingOptions& options) noexcept;

                /** @brief Holds when the run ends. */
                EarlyStoppingOptions options_;

                /** @brief Holds the best value; not finite before the first finite one. */
                double best_;

                /** @brief Counts the observations since the best value. */
                std::uint64_t stale_ = 0;

                /** @brief Counts every observation taken. */
                std::uint64_t seen_ = 0;
        };
    } // namespace Train
} // namespace SushiAI
