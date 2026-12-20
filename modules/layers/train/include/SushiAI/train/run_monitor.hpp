/**************************************************************************/
/* run_monitor.hpp                                                        */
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
 * @file run_monitor.hpp
 * @brief Declares what a run does with the metrics of an epoch once the epoch has ended.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/train/watched_metric.hpp>

namespace SushiAI
{
    namespace Train
    {
        class CheckpointPolicy;
        class EarlyStopping;
        class MetricSink;

        /**
         * @class RunMonitor
         * @brief Writes the records of an epoch to its sinks, then gives the watched value to
         *        the early stopping and to the checkpoint policy, in that order.
         */
        class RunMonitor final
        {
            public:
                /**
                 * @brief Adds a sink every record goes to.
                 * @param sink Outlives the monitor.
                 * @return Success, or OutOfMemory when the list cannot grow.
                 */
                [[nodiscard]] Status add_sink(MetricSink& sink) noexcept;

                /**
                 * @brief Sets the counter that ends the run and the value it is given.
                 * @param stopping Outlives the monitor; a second call is fatal.
                 * @return Success, or OutOfMemory when the name cannot be kept.
                 */
                [[nodiscard]] Status watch_for_stopping(EarlyStopping& stopping,
                                                        const WatchedMetric& watched) noexcept;

                /**
                 * @brief Sets the policy that writes checkpoints and the value it is given.
                 * @param policy Outlives the monitor; a second call is fatal.
                 * @return Success, or OutOfMemory when the name cannot be kept.
                 */
                [[nodiscard]] Status watch_for_checkpoints(CheckpointPolicy& policy,
                                                           const WatchedMetric& watched) noexcept;

                /**
                 * @brief Takes what one epoch measured; an epoch whose watched split measured
                 *        nothing gives the counter no observation and the policy no value, so
                 *        the policy writes its last file alone.
                 * @return Success, or the first failure of a sink, of a watched value the
                 *         epoch lacks, or of the checkpoint policy.
                 */
                [[nodiscard]] Status observe(const EpochMetrics& epoch) noexcept;

                /** @brief Returns whether the early stopping has waited long enough. */
                [[nodiscard]] bool should_stop() const noexcept;

            private:
                /** @brief Holds the sinks every record goes to; none is owned. */
                std::vector<MetricSink*> sinks_;

                /** @brief Holds the counter that ends the run, or null. */
                EarlyStopping* stopping_ = nullptr;

                /** @brief Names the value the counter is given. */
                WatchedMetric stopping_metric_;

                /** @brief Holds the policy that writes checkpoints, or null. */
                CheckpointPolicy* policy_ = nullptr;

                /** @brief Names the value the policy is given. */
                WatchedMetric policy_metric_;
        };
    } // namespace Train
} // namespace SushiAI
