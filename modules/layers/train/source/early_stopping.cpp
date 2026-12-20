/**************************************************************************/
/* early_stopping.cpp                                                     */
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
 * @file early_stopping.cpp
 * @brief Counts the observations of a metric since its best value and keeps that count.
 * @author Mustafa Garip
 */

#include <SushiAI/train/early_stopping.hpp>

#include <cmath>
#include <limits>
#include <string>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/seam/seam.hpp>

#include "kept_scalars.hpp"

namespace SushiAI
{
    namespace Train
    {
        EarlyStopping::EarlyStopping(const EarlyStoppingOptions& options) noexcept
            : options_(options), best_(std::numeric_limits<double>::quiet_NaN())
        {

        }

        Result<std::unique_ptr<EarlyStopping>> EarlyStopping::make(
            const EarlyStoppingOptions& options) noexcept
        {
            SA_FAIL_IF(options.patience < 1, StatusCode::InvalidDescription,
                       "'patience' is {}, but a run waits at least one observation for a "
                       "better value",
                       options.patience);
            SA_FAIL_IF(!std::isfinite(options.min_delta) || options.min_delta < 0.0,
                       StatusCode::InvalidDescription,
                       "'min_delta' is {}, but it is the finite margin, zero or more, a value "
                       "must beat the best one by",
                       options.min_delta);

            return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate,
                                                  [&options]()
            {
                return std::unique_ptr<EarlyStopping>(new EarlyStopping(options));
            });
        }

        bool EarlyStopping::observe(double value) noexcept
        {
            ++seen_;

            if (improves(options_.goal, value, best_, options_.min_delta))
            {
                best_ = value;
                stale_ = 0;
                return true;
            }

            ++stale_;
            return false;
        }

        bool EarlyStopping::should_stop() const noexcept
        {
            return stale_ >= static_cast<std::uint64_t>(options_.patience);
        }

        std::optional<double> EarlyStopping::best() const noexcept
        {
            if (!std::isfinite(best_))
                return std::nullopt;

            return best_;
        }

        std::int64_t EarlyStopping::stale() const noexcept
        {
            return static_cast<std::int64_t>(stale_);
        }

        Status EarlyStopping::append_run_state(Optim::RunState& state) noexcept
        {
            return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                state.scalars.push_back(
                    Optim::StateScalar{std::string(K_EARLY_STOPPING_BEST_STATE), best_});
                state.scalars.push_back(
                    Optim::StateScalar{std::string(K_EARLY_STOPPING_STALE_STATE), stale_});
                state.scalars.push_back(
                    Optim::StateScalar{std::string(K_EARLY_STOPPING_SEEN_STATE), seen_});
                return Status();
            });
        }

        Status EarlyStopping::restore_run_scalars(
            SushiRuntime::span<const Optim::StateScalar> scalars) noexcept
        {
            SA_TRY_ASSIGN(const double best,
                          Detail::read_kept_real(scalars, K_EARLY_STOPPING_BEST_STATE,
                                                 K_EARLY_STOPPING_KEY));
            SA_TRY_ASSIGN(const std::uint64_t stale,
                          Detail::read_kept_count(scalars, K_EARLY_STOPPING_STALE_STATE,
                                                  K_EARLY_STOPPING_KEY));
            SA_TRY_ASSIGN(const std::uint64_t seen,
                          Detail::read_kept_count(scalars, K_EARLY_STOPPING_SEEN_STATE,
                                                  K_EARLY_STOPPING_KEY));

            best_ = best;
            stale_ = stale;
            seen_ = seen;
            return Status();
        }
    } // namespace Train
} // namespace SushiAI
