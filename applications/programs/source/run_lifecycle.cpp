/**************************************************************************/
/* run_lifecycle.cpp                                                      */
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
 * @file run_lifecycle.cpp
 * @brief Builds and drives what a training run does at the end of a step and of an epoch.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "The life of a run".
 */

#include "run_lifecycle.hpp"

#include <algorithm>
#include <filesystem>
#include <ios>
#include <iostream>
#include <system_error>
#include <utility>

#include <SushiLog/text/text_format.hpp>
#include <SushiLog/text/value_text.hpp>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/io/run_progress.hpp>
#include <SushiAI/log/log.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/lifecycle_sections.hpp>
#include <SushiAI/train/metric_sink_registry.hpp>
#include <SushiAI/train/metrics.hpp>
#include <SushiAI/train/watched_metric.hpp>

#include "programs_log_category.hpp"
#include "validation_pass.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Returns whether a resumed run finds records at @p path to go on behind. */
            [[nodiscard]] bool holds_records(const std::filesystem::path& path)
            {
                std::error_code failed;
                const std::uintmax_t size = std::filesystem::file_size(path, failed);
                return !failed && size > 0;
            }

            /** @brief Prints what the validation of epoch @p epoch measured. */
            void print_validation(std::int64_t epoch, const Train::Metrics& measured)
            {
                std::cout << SushiLog::format_text("  epoch {} validation",
                                                   SushiLog::right(epoch, 3));
                for (const Train::Metric& metric : measured.all())
                    std::cout << SushiLog::format_text(
                        "   {} {}", metric.name,
                        SushiLog::right(Train::describe_metric_value(metric), 7));

                std::cout << "\n";
            }
        } // namespace

        RunLifecycle::RunLifecycle() = default;

        RunLifecycle::~RunLifecycle() = default;

        Result<std::unique_ptr<RunLifecycle>> RunLifecycle::make(
            const Config::TrainSpec& spec,
            SushiRuntime::span<const std::string_view> train_metrics,
            SushiRuntime::span<const std::string_view> validation_metrics)
        {
            const auto names_of = [&](const Train::WatchedMetric& watched)
            {
                return watched.split == Train::MetricSplit::Validation ? validation_metrics
                                                                      : train_metrics;
            };
            const bool has_validation = spec.validation.has_value();
            SA_TRY_ASSIGN(std::optional<Train::EarlyStoppingSection> stopping,
                          Train::read_early_stopping_section(spec.early_stopping,
                                                             has_validation));
            SA_TRY_ASSIGN(std::optional<Train::CheckpointPolicySection> policy,
                          Train::read_checkpoint_policy_section(spec.checkpoint_policy,
                                                                spec.base, has_validation));
            SA_TRY_ASSIGN(const std::optional<Train::SpikeGuardOptions> guard,
                          Train::read_spike_guard_section(spec.spike_guard));

            if (!stopping && !policy && !guard && spec.metric_sinks.is_null() && !has_validation)
                return std::unique_ptr<RunLifecycle>();

            std::unique_ptr<RunLifecycle> made(new RunLifecycle());

            if (stopping)
            {
                SA_TRY(SA_ANNOTATE(Train::check_watched_metric(stopping->watched,
                                                               names_of(stopping->watched),
                                                               has_validation),
                                   "'{}'", Train::K_EARLY_STOPPING_KEY));
                SA_TRY_ASSIGN(made->stopping_, Train::EarlyStopping::make(stopping->options));
                SA_TRY(made->monitor_.watch_for_stopping(*made->stopping_, stopping->watched));
            }

            if (policy)
            {
                SA_TRY(SA_ANNOTATE(Train::check_watched_metric(policy->watched,
                                                               names_of(policy->watched),
                                                               has_validation),
                                   "'{}'", Train::K_CHECKPOINT_POLICY_KEY));
                made->store_ = std::make_unique<RunCheckpointStore>();
                SA_TRY_ASSIGN(made->policy_,
                              Train::CheckpointPolicy::make(policy->options, *made->store_));
                SA_TRY(made->monitor_.watch_for_checkpoints(*made->policy_, policy->watched));
            }

            if (guard)
            {
                const Result<Train::SpikeGuard> built = Train::SpikeGuard::make(*guard);
                SA_TRY(SA_ANNOTATE(built.status(), "'{}'", Train::K_SPIKE_GUARD_KEY));
                made->guard_.emplace(built.value());
            }

            // A sink holds the records of both splits, so it takes each name once.
            std::vector<std::string_view> columns(train_metrics.begin(), train_metrics.end());
            for (const std::string_view name : validation_metrics)
            {
                if (std::find(columns.begin(), columns.end(), name) == columns.end())
                    columns.push_back(name);
            }
            SA_TRY(made->open_sinks(
                spec, SushiRuntime::span<const std::string_view>(columns.data(), columns.size())));

            return std::move(made);
        }

        Status RunLifecycle::open_sinks(const Config::TrainSpec& spec,
                                        SushiRuntime::span<const std::string_view> metric_names)
        {
            SA_TRY_ASSIGN(const std::vector<Train::MetricSinkSection> entries,
                          Train::read_metric_sinks_section(spec.metric_sinks, spec.base));

            for (const Train::MetricSinkSection& entry : entries)
            {
                const Result<const Train::MetricSinkEntry*> row =
                    Train::find_metric_sink(entry.type);
                SA_TRY(SA_ANNOTATE(row.status(), "'{}'", Train::K_METRIC_SINKS_KEY));

                std::error_code failed;
                const std::filesystem::path folder = entry.path.parent_path();
                if (!folder.empty())
                    std::filesystem::create_directories(folder, failed);

                SA_FAIL_IF(static_cast<bool>(failed), StatusCode::InvalidFile,
                           "could not create the folder '{}' of a metric sink: {}",
                           folder.generic_string(), failed.message());

                // A resumed run goes on behind the records the saved run wrote.
                const bool continued = !spec.resume.empty() && holds_records(entry.path);
                const std::ios::openmode mode =
                    std::ios::out | (continued ? std::ios::app : std::ios::trunc);
                files_.push_back(std::make_unique<std::ofstream>(entry.path, mode));
                SA_FAIL_IF(!files_.back()->is_open(), StatusCode::InvalidFile,
                           "could not open '{}' to write the metrics of the run",
                           entry.path.generic_string());

                const Train::SinkStart start =
                    continued ? Train::SinkStart::Continued : Train::SinkStart::Fresh;
                SA_TRY_ASSIGN(std::unique_ptr<Train::MetricSink> sink,
                              row.value()->make(*files_.back(), metric_names, start));
                sinks_.push_back(std::move(sink));
                SA_TRY(monitor_.add_sink(*sinks_.back()));
            }

            return Status();
        }

        Status RunLifecycle::append_keepers(std::vector<Optim::RunStateKeeper*>& keepers)
        {
            return Detail::guard(Detail::SeamPhase::Allocate, [&]()
            {
                if (stopping_ != nullptr)
                    keepers.push_back(stopping_.get());

                if (policy_ != nullptr)
                    keepers.push_back(policy_.get());

                return Status();
            });
        }

        void RunLifecycle::bind(const PreparedRun& run, ValidationPass* validation) noexcept
        {
            run_ = &run;
            validation_ = validation;

            if (store_ != nullptr)
                store_->bind(run);
        }

        Status RunLifecycle::after_step(const Train::StepMetrics& step, std::size_t batch)
        {
            SA_TRY(mean_.add(step.loss, step.metrics));

            if (!guard_ || guard_->observe(step.loss) == Train::LossVerdict::Healthy)
                return Status();

            const std::int64_t epoch = epochs_finished_ + 1;
            SA_FAIL_IF(guard_->should_stop(), StatusCode::InvalidDescription,
                       "the loss left its recent range {} steps in a row, the last at epoch "
                       "{} batch {} with a loss of {} against a mean of {}; lower the "
                       "learning rate or state 'clip_norm' in the optimizer block",
                       guard_->consecutive(), epoch, batch, step.loss, guard_->mean());

            SA_LOG_WARN(K_PROGRAMS_LOG_CATEGORY,
                        "the loss {} of epoch {} batch {} is a spike against a mean of {} and "
                        "a deviation of {}; the run goes on and counts {} in a row",
                        step.loss, epoch, batch, guard_->mean(), guard_->deviation(),
                        guard_->consecutive());

            return Status();
        }

        Result<bool> RunLifecycle::after_epoch(const UpdateAt& at, std::size_t step_runs)
        {
            SA_FATAL_IF(run_ == nullptr, "A run lifecycle ended an epoch before bind()");

            const std::int64_t epoch = static_cast<std::int64_t>(run_->start.epoch) + at.epoch;
            const Train::Metrics trained = mean_.metrics();

            Train::EpochMetrics measured;
            measured.epoch = epoch;
            measured.updates = static_cast<std::int64_t>(run_->optimizer.step_count());
            measured.train_loss = mean_.loss();
            measured.train = trained.all();

            std::optional<Train::Metrics> validated;
            if (validation_ != nullptr && validation_->is_due(epoch))
            {
                SA_TRY_ASSIGN(validated, validation_->run());
                measured.validation = validated->all();
                print_validation(epoch, *validated);
            }

            if (store_ != nullptr)
            {
                IO::RunProgress progress;
                progress.seed = run_->start.seed;
                progress.step_runs = static_cast<std::uint64_t>(step_runs);
                progress.epoch = static_cast<std::uint64_t>(epoch);
                progress.batch = 0;
                store_->set_progress(progress);
            }

            SA_TRY(monitor_.observe(measured));
            mean_.reset();
            ++epochs_finished_;

            if (!monitor_.should_stop())
                return true;

            std::cout << SushiLog::format_text(
                "  stopped behind epoch {}: the watched metric has not improved for {} "
                "epochs\n",
                epoch, stopping_->stale());

            return false;
        }
    } // namespace Apps
} // namespace SushiAI
