/**************************************************************************/
/* checkpoint_policy.cpp                                                  */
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
 * @file checkpoint_policy.cpp
 * @brief Decides which checkpoints of a run are written, and removes the ones it lets go.
 * @author Mustafa Garip
 */

#include <SushiAI/train/checkpoint_policy.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/seam/seam.hpp>

#include "kept_scalars.hpp"

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Names the scalar that holds the best value a policy has seen. */
            constexpr std::string_view K_BEST_STATE = "checkpoint_policy.best";

            /** @brief Names the scalar that counts the epoch files a policy keeps. */
            constexpr std::string_view K_KEPT_STATE = "checkpoint_policy.kept";

            /** @brief Returns the name of the scalar that holds @p field of kept file @p index. */
            [[nodiscard]] std::string kept_scalar_name(std::size_t index, std::string_view field)
            {
                return SushiLog::format_text("{}.{}.{}", K_KEPT_STATE, index, field);
            }
        } // namespace

        CheckpointPolicy::CheckpointPolicy(const CheckpointPolicyOptions& options,
                                           CheckpointStore& store) noexcept
            : options_(options),
              store_(&store),
              best_(std::numeric_limits<double>::quiet_NaN())
        {

        }

        Result<std::unique_ptr<CheckpointPolicy>> CheckpointPolicy::make(
            const CheckpointPolicyOptions& options, CheckpointStore& store) noexcept
        {
            SA_FAIL_IF(options.directory.empty(), StatusCode::InvalidDescription,
                       "'{}' names no 'directory' to write its files into",
                       K_CHECKPOINT_POLICY_KEY);
            SA_FAIL_IF(options.keep_top_k < 0, StatusCode::InvalidDescription,
                       "'keep_top_k' is {}, but it counts the epoch files a run keeps",
                       options.keep_top_k);
            SA_FAIL_IF(!options.save_last && !options.save_best && options.keep_top_k == 0,
                       StatusCode::InvalidDescription,
                       "'{}' writes no file: 'save_last' and 'save_best' are false and "
                       "'keep_top_k' is 0; remove the key or ask for one of the three",
                       K_CHECKPOINT_POLICY_KEY);

            return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate,
                                                  [&options, &store]()
            {
                return std::unique_ptr<CheckpointPolicy>(new CheckpointPolicy(options, store));
            });
        }

        Status CheckpointPolicy::observe(std::int64_t epoch, double value) noexcept
        {
            return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                            [&]() -> Status
            {
                const bool is_best = improves(options_.goal, value, best_, 0.0);
                if (is_best)
                    best_ = value;

                // Every file is written after the policy has decided, so it holds the decision.
                SA_TRY(keep_among_best(epoch, value));

                if (is_best && options_.save_best)
                {
                    SA_TRY(store_->save(options_.directory / K_BEST_CHECKPOINT_FILE));
                }

                if (options_.save_last)
                {
                    SA_TRY(store_->save(options_.directory / K_LAST_CHECKPOINT_FILE));
                }

                return Status();
            });
        }

        Status CheckpointPolicy::keep_among_best(std::int64_t epoch, double value)
        {
            if (options_.keep_top_k == 0 || !std::isfinite(value))
                return Status();

            const MetricGoal goal = options_.goal;
            const auto position = std::find_if(kept_.begin(), kept_.end(),
                                               [goal, value](const KeptCheckpoint& held)
            {
                return improves(goal, value, held.value, 0.0);
            });

            const std::size_t limit = static_cast<std::size_t>(options_.keep_top_k);
            if (position == kept_.end() && kept_.size() >= limit)
                return Status();

            kept_.insert(position, KeptCheckpoint{epoch, value});

            if (kept_.size() <= limit)
                return store_->save(epoch_path(epoch));

            const KeptCheckpoint dropped = kept_.back();
            kept_.pop_back();
            SA_TRY(store_->save(epoch_path(epoch)));

            return store_->remove(epoch_path(dropped.epoch));
        }

        std::optional<double> CheckpointPolicy::best() const noexcept
        {
            if (!std::isfinite(best_))
                return std::nullopt;

            return best_;
        }

        SushiRuntime::span<const KeptCheckpoint> CheckpointPolicy::kept() const noexcept
        {
            return SushiRuntime::span<const KeptCheckpoint>(kept_.data(), kept_.size());
        }

        std::filesystem::path CheckpointPolicy::epoch_path(std::int64_t epoch) const
        {
            return options_.directory / SushiLog::format_text("epoch_{}.sushi", epoch);
        }

        Status CheckpointPolicy::append_run_state(Optim::RunState& state) noexcept
        {
            return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                state.scalars.push_back(Optim::StateScalar{std::string(K_BEST_STATE), best_});
                state.scalars.push_back(
                    Optim::StateScalar{std::string(K_KEPT_STATE),
                                       static_cast<std::uint64_t>(kept_.size())});

                for (std::size_t index = 0; index < kept_.size(); ++index)
                {
                    state.scalars.push_back(
                        Optim::StateScalar{kept_scalar_name(index, "epoch"),
                                           static_cast<std::uint64_t>(kept_[index].epoch)});
                    state.scalars.push_back(
                        Optim::StateScalar{kept_scalar_name(index, "value"),
                                           kept_[index].value});
                }

                return Status();
            });
        }

        Status CheckpointPolicy::restore_run_scalars(
            SushiRuntime::span<const Optim::StateScalar> scalars) noexcept
        {
            return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                            [&]() -> Status
            {
                SA_TRY_ASSIGN(const double best,
                              Detail::read_kept_real(scalars, K_BEST_STATE,
                                                     K_CHECKPOINT_POLICY_KEY));
                SA_TRY_ASSIGN(const std::uint64_t count,
                              Detail::read_kept_count(scalars, K_KEPT_STATE,
                                                      K_CHECKPOINT_POLICY_KEY));
                SA_FAIL_IF(count > static_cast<std::uint64_t>(options_.keep_top_k),
                           StatusCode::Incompatible,
                           "The run state keeps {} epoch files, but 'keep_top_k' of this run "
                           "is {}; resume with the count the saved run had",
                           count, options_.keep_top_k);

                std::vector<KeptCheckpoint> kept;
                kept.reserve(static_cast<std::size_t>(count));
                for (std::size_t index = 0; index < static_cast<std::size_t>(count); ++index)
                {
                    SA_TRY_ASSIGN(const std::uint64_t epoch,
                                  Detail::read_kept_count(scalars,
                                                          kept_scalar_name(index, "epoch"),
                                                          K_CHECKPOINT_POLICY_KEY));
                    SA_TRY_ASSIGN(const double value,
                                  Detail::read_kept_real(scalars,
                                                         kept_scalar_name(index, "value"),
                                                         K_CHECKPOINT_POLICY_KEY));
                    kept.push_back(KeptCheckpoint{static_cast<std::int64_t>(epoch), value});
                }

                best_ = best;
                kept_ = std::move(kept);
                return Status();
            });
        }
    } // namespace Train
} // namespace SushiAI
