/**************************************************************************/
/* run_monitor.cpp                                                        */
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
 * @file run_monitor.cpp
 * @brief Writes the records of an epoch and feeds the watchers of a run.
 * @author Mustafa Garip
 */

#include <SushiAI/train/run_monitor.hpp>

#include <limits>
#include <optional>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/checkpoint_policy.hpp>
#include <SushiAI/train/early_stopping.hpp>
#include <SushiAI/train/metric_sink.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Stands for the watched value of an epoch that measured none. */
            constexpr double K_NO_VALUE = std::numeric_limits<double>::quiet_NaN();
        } // namespace

        Status RunMonitor::add_sink(MetricSink& sink) noexcept
        {
            return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                sinks_.push_back(&sink);
                return Status();
            });
        }

        Status RunMonitor::watch_for_stopping(EarlyStopping& stopping,
                                              const WatchedMetric& watched) noexcept
        {
            SA_FATAL_IF(stopping_ != nullptr, "A run monitor was given a second early stopping");

            return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                stopping_metric_ = watched;
                stopping_ = &stopping;
                return Status();
            });
        }

        Status RunMonitor::watch_for_checkpoints(CheckpointPolicy& policy,
                                                 const WatchedMetric& watched) noexcept
        {
            SA_FATAL_IF(policy_ != nullptr, "A run monitor was given a second checkpoint policy");

            return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                policy_metric_ = watched;
                policy_ = &policy;
                return Status();
            });
        }

        Status RunMonitor::observe(const EpochMetrics& epoch) noexcept
        {
            const MetricRecord trained{K_TRAIN_SPLIT, epoch.epoch, epoch.updates,
                                       epoch.train_loss, epoch.train};
            for (MetricSink* const sink : sinks_)
            {
                SA_TRY(sink->write(trained));
            }

            if (epoch.validation)
            {
                const MetricRecord validated{K_VALIDATION_SPLIT, epoch.epoch, epoch.updates,
                                             std::nullopt, *epoch.validation};
                for (MetricSink* const sink : sinks_)
                {
                    SA_TRY(sink->write(validated));
                }
            }

            if (stopping_ != nullptr)
            {
                SA_TRY_ASSIGN(const std::optional<double> value,
                              watched_value(epoch, stopping_metric_));
                if (value)
                    (void)stopping_->observe(*value);
            }

            // The policy follows the counter, so a file it writes holds the counter's new state.
            if (policy_ != nullptr)
            {
                SA_TRY_ASSIGN(const std::optional<double> value,
                              watched_value(epoch, policy_metric_));
                SA_TRY(policy_->observe(epoch.epoch, value.value_or(K_NO_VALUE)));
            }

            return Status();
        }

        bool RunMonitor::should_stop() const noexcept
        {
            return stopping_ != nullptr && stopping_->should_stop();
        }
    } // namespace Train
} // namespace SushiAI
