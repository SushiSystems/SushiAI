/**************************************************************************/
/* classification_report.cpp                                              */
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
 * @file classification_report.cpp
 * @brief Implements the classifier report of sushiai inference.
 * @author Mustafa Garip
 */

#include "classification_report.hpp"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiLog/text/text_format.hpp>
#include <SushiLog/text/value_text.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/io/checkpoint_annotations.hpp>
#include <SushiAI/profile/profile.hpp>
#include <SushiAI/profile/timelines.hpp>
#include <SushiAI/train/calibration.hpp>
#include <SushiAI/train/evaluation_step.hpp>


namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Holds what the report reads from every batch. */
            struct ClassScores
            {
                /** @brief Counts the samples predicted to be each output. */
                std::vector<std::size_t> predicted_counts;

                /** @brief Counts the samples read. */
                std::size_t samples = 0;

                /** @brief Counts the labelled samples predicted right. */
                std::size_t agreeing = 0;

                /** @brief Holds [samples, outputs] logits, kept when the data is labelled. */
                std::vector<float> logits;

                /** @brief Holds one label per sample, kept when the data is labelled. */
                std::vector<std::int32_t> labels;
            };

            /** @brief Returns the index of the largest of @p count values. */
            [[nodiscard]] std::int64_t argmax_row(const float* row, std::int64_t count) noexcept
            {
                std::int64_t best = 0;
                for (std::int64_t i = 1; i < count; ++i)
                    if (row[i] > row[best])
                        best = i;
                return best;
            }

            /** @brief Adds the scores of one batch, and its labels when @p labels is not null. */
            void add_batch(const std::vector<float>& values, const std::int32_t* labels,
                           std::int64_t rows, std::int64_t outputs, ClassScores& scores)
            {
                for (std::int64_t r = 0; r < rows; ++r)
                {
                    const std::int64_t predicted =
                        argmax_row(values.data() + r * outputs, outputs);
                    ++scores.predicted_counts[static_cast<std::size_t>(predicted)];
                    ++scores.samples;
                    if (labels == nullptr)
                        continue;

                    scores.labels.push_back(labels[r]);
                    if (predicted == labels[r])
                        ++scores.agreeing;
                }

                if (labels != nullptr)
                    scores.logits.insert(scores.logits.end(), values.begin(), values.end());
            }

            /**
             * @brief Runs every batch and collects the scores of @p tensor, or of @p averaged
             *        over the views when it is set.
             */
            [[nodiscard]] Result<ClassScores> run_classifier(PreparedInference& run,
                                                             const SushiBLAS::Tensor& tensor,
                                                             bool labelled,
                                                             const BatchScores& averaged)
            {
                const Data::Dataset& dataset = run.dataset;
                const std::int64_t rows = dataset.batch_size();
                const std::int64_t outputs = tensor.shape[1];
                ClassScores scores;
                scores.predicted_counts.assign(static_cast<std::size_t>(outputs), 0);

                Data::Batch batch;
                for (std::size_t b = 0; b < dataset.batch_count(); ++b)
                {
                    Profile::mark_period(Profile::Timeline::InferenceBatch);
                    {
                        SA_ZONE("data", "read");
                        SA_TRY(dataset.read(b, batch));
                    }
                    std::vector<float> values;
                    if (averaged)
                    {
                        SA_TRY(averaged(batch, values));
                    }
                    else
                    {
                        SA_TRY(run.step.run_batch(batch));
                        SA_TRY_ASSIGN(values, read_elements<float>(tensor));
                    }

                    const Data::BatchTarget* const target =
                        labelled ? Data::find_target(batch.targets, Data::K_ROLE_LABELS)
                                 : nullptr;
                    SA_FAIL_IF(labelled && target == nullptr, StatusCode::InvalidDescription,
                               "batch {} of the '{}' data holds no '{}' role, which the data "
                               "declares",
                               b, dataset.name(), Data::K_ROLE_LABELS);
                    const std::int32_t* const labels =
                        target != nullptr ? target->values.data_as<std::int32_t>() : nullptr;

                    add_batch(values, labels, rows, outputs, scores);
                }

                return scores;
            }

            /** @brief Prints how many samples each output was predicted for. */
            void print_predictions(const ClassScores& scores, std::size_t batches)
            {
                std::cout << SushiLog::format_text("Evaluated {} samples over {} batches.\n\n",
                                                   scores.samples, batches);
                std::cout << "  output  predicted\n";
                for (std::size_t i = 0; i < scores.predicted_counts.size(); ++i)
                {
                    const double share = 100.0
                                         * static_cast<double>(scores.predicted_counts[i])
                                         / static_cast<double>(scores.samples);
                    std::cout << SushiLog::format_text(
                        "  {}  {} ({}%)\n", SushiLog::right(i, 6),
                        SushiLog::right(scores.predicted_counts[i], 9),
                        SushiLog::right(SushiLog::fixed(share, 2), 5));
                }
            }

            /** @brief Prints the loss and calibration of @p scores at @p temperature. */
            [[nodiscard]] Status print_calibration(const ClassScores& scores,
                                                   std::int64_t classes, double temperature,
                                                   std::string_view origin)
            {
                const SushiRuntime::span<const float> logits(scores.logits.data(),
                                                             scores.logits.size());
                const SushiRuntime::span<const std::int32_t> labels(scores.labels.data(),
                                                                    scores.labels.size());
                SA_TRY_ASSIGN(const double loss, Train::mean_negative_log_likelihood(
                                                     logits, labels, classes, temperature));
                SA_TRY_ASSIGN(const double error, Train::expected_calibration_error(
                                                      logits, labels, classes, temperature));
                SA_TRY_ASSIGN(const double brier,
                              Train::brier_score(logits, labels, classes, temperature));

                std::cout << SushiLog::format_text(
                    "temperature {} ({}): negative log-likelihood {}, calibration error {}%, "
                    "Brier score {}\n",
                    SushiLog::fixed(temperature, 4), origin, SushiLog::fixed(loss, 4),
                    SushiLog::fixed(100.0 * error, 2), SushiLog::fixed(brier, 4));

                return Status();
            }

            /** @brief Fits the temperature of @p scores and writes the weights that carry it. */
            [[nodiscard]] Status write_calibrated(const ClassScores& scores, std::int64_t classes,
                                                  const PreparedInference& run,
                                                  const std::filesystem::path& calibrated)
            {
                SA_TRY_ASSIGN(const double temperature,
                              Train::fit_temperature(
                                  SushiRuntime::span<const float>(scores.logits.data(),
                                                                  scores.logits.size()),
                                  SushiRuntime::span<const std::int32_t>(scores.labels.data(),
                                                                         scores.labels.size()),
                                  classes));
                SA_TRY(print_calibration(scores, classes, temperature, "fitted on this data"));

                const IO::CheckpointAnnotation annotation{
                    std::string(IO::K_TEMPERATURE_ANNOTATION), temperature};
                SA_TRY(IO::annotate_checkpoint(
                    run.weights_path, calibrated,
                    SushiRuntime::span<const IO::CheckpointAnnotation>(&annotation, 1)));
                std::cout << SushiLog::format_text("Calibrated weights written to {}\n",
                                                   calibrated.string());

                return Status();
            }

            /** @brief Returns the temperature the weights of @p run carry, or 1 and no origin. */
            [[nodiscard]] Result<std::pair<double, std::string_view>> stored_temperature(
                const PreparedInference& run)
            {
                SA_TRY_ASSIGN(const std::vector<IO::CheckpointAnnotation> annotations,
                              IO::read_checkpoint_annotations(run.weights_path));
                for (const IO::CheckpointAnnotation& entry : annotations)
                {
                    if (entry.name == IO::K_TEMPERATURE_ANNOTATION)
                        return std::pair<double, std::string_view>(entry.value,
                                                                   "from the checkpoint");
                }

                return std::pair<double, std::string_view>(1.0, "none stored");
            }

            /** @brief Returns whether the model's last row already turns logits into shares. */
            [[nodiscard]] bool ends_in_softmax(const Config::ModelSpec& model) noexcept
            {
                return !model.layers.empty() && model.layers.back().type == "softmax";
            }
        } // namespace

        Status report_classes(PreparedInference& run, std::string_view output,
                              const std::optional<std::filesystem::path>& calibrated,
                              ViewScoringFactory view_scoring)
        {
            SA_FAIL_IF(run.views.has_value() && (view_scoring == nullptr || calibrated),
                       StatusCode::InvalidDescription,
                       "--tta scores averaged probabilities: it needs a build with vision and "
                       "does not fit a temperature; leave out --calibrate");
            SA_TRY_ASSIGN(const SushiBLAS::Tensor* const tensor, run.step.output(output));
            SA_FAIL_IF(tensor->rank != 2, StatusCode::InvalidDescription,
                       "'{}' publishes '{}' with rank {}, but the report counts classes and reads "
                       "[batch, classes]",
                       run.model_path.string(), output, tensor->rank);

            const std::int64_t outputs = tensor->shape[1];
            print_inference_header(run, SushiLog::format_text("{} outputs", outputs));

            // Top-1 agreement needs one output per class; see applications/programs/README.md.
            const Data::TargetDescription* const described =
                Data::find_target(run.dataset.targets(), Data::K_ROLE_LABELS);
            const std::int64_t classes = described != nullptr ? described->classes : 0;
            const bool labelled = outputs == classes;
            const bool calibratable =
                !run.views && labelled && outputs > 1 && !ends_in_softmax(run.model);
            SA_FAIL_IF(calibrated.has_value() && !calibratable, StatusCode::InvalidDescription,
                       "calibration needs logits of at least two outputs and one label per class;"
                       " '{}' has {} outputs against {} classes{}",
                       run.model_path.string(), outputs, classes,
                       ends_in_softmax(run.model) ? " and ends in softmax" : "");

            BatchScores averaged;
            if (run.views)
            {
                SA_TRY_ASSIGN(averaged, view_scoring(run, output, ends_in_softmax(run.model)));
            }
            SA_TRY_ASSIGN(const ClassScores scores,
                          run_classifier(run, *tensor, labelled, averaged));
            print_predictions(scores, run.dataset.batch_count());

            if (!labelled)
            {
                std::cout << SushiLog::format_text(
                    "\nThe model has {} outputs and the data {} classes, so top-1 agreement "
                    "is not comparable and is not reported.\n",
                    outputs, classes);
                return Status();
            }

            std::cout << SushiLog::format_text(
                "\ntop-1 agreement with the labels: {}/{} = {}%\n", scores.agreeing,
                scores.samples,
                SushiLog::fixed(100.0 * static_cast<double>(scores.agreeing)
                                    / static_cast<double>(scores.samples),
                                2));
            if (!calibratable)
                return Status();

            SA_TRY_ASSIGN(const auto stored, stored_temperature(run));
            SA_TRY(print_calibration(scores, classes, stored.first, stored.second));
            if (calibrated.has_value())
                SA_TRY(write_calibrated(scores, classes, run, *calibrated));

            return Status();
        }
    } // namespace Apps
} // namespace SushiAI
