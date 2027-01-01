/**************************************************************************/
/* detection_validation_pass.cpp                                          */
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
 * @file detection_validation_pass.cpp
 * @brief Implements the validation pass of the detection runs.
 * @author Mustafa Garip
 */

#include "detection_validation_pass.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include <SushiAI/data/roles.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/vision/detect/average_precision.hpp>
#include <SushiAI/vision/detect/batch_average_precision.hpp>
#include <SushiAI/vision/detect/detection_row.hpp>
#include <SushiAI/vision/detect/ground_truth.hpp>
#include <SushiAI/vision/inference/anchor_detection_decoder.hpp>
#include <SushiAI/vision/inference/free_detection_decoder.hpp>
#include <SushiAI/vision/inference/host_readback.hpp>
#include <SushiAI/vision/inference/yolox_detection_decoder.hpp>
#include <SushiAI/vision/training/anchor_objective_factory.hpp>
#include <SushiAI/vision/training/detection_run_check.hpp>
#include <SushiAI/vision/training/free_objective_factory.hpp>
#include <SushiAI/vision/training/truth_from_roles.hpp>
#include <SushiAI/vision/training/yolox_objective_factory.hpp>

#include "training_setup.hpp"
#include "validation_pass.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Names the metrics a detection pass reports. */
            constexpr std::string_view K_DETECTION_METRICS[] = {"map50", "map50_95"};

            /** @brief Decodes the validation batches and scores the boxes against the truth. */
            class DetectionValidationPass final : public ValidationPass
            {
                public:
                    /**
                     * @brief Builds the pass of a model of @p classes classes.
                     * @param decoder Decodes the outputs of the family; never null.
                     * @return The pass; Incompatible for data of another batch or roles than the
                     *         training reads; or the failure of a trace or of the binding.
                     */
                    [[nodiscard]] static Result<std::unique_ptr<ValidationPass>> make(
                        const ValidationContext& context, std::int64_t classes,
                        std::unique_ptr<Vision::Inference::DetectionDecoder> decoder)
                    {
                        SA_TRY_ASSIGN(std::unique_ptr<Data::Dataset> dataset,
                                      make_validation_dataset(context));

                        Vision::Training::DetectionRunSubject subject;
                        subject.run_name = "The validation pass";
                        subject.batch_origin = "training data reads";
                        subject.batch = context.setup.dataset().batch_size();
                        subject.classes = classes;
                        subject.reads_sample_weight =
                            context.setup.built().leaves.accepts(Data::K_ROLE_SAMPLE_WEIGHT);
                        SA_TRY(Vision::Training::check_detection_run(
                            *dataset, subject, Vision::Training::DetectionRunPlan{}));

                        std::unique_ptr<DetectionValidationPass> pass(new DetectionValidationPass(
                            context, std::move(dataset), std::move(decoder)));
                        SA_TRY(pass->compile(context));

                        return std::unique_ptr<ValidationPass>(std::move(pass));
                    }

                private:
                    /** @brief Holds the parts that need no trace; compile() fills the others. */
                    DetectionValidationPass(
                        const ValidationContext& context, std::unique_ptr<Data::Dataset> dataset,
                        std::unique_ptr<Vision::Inference::DetectionDecoder> decoder) noexcept
                        : ValidationPass(context),
                          dataset_(std::move(dataset)),
                          pool_(context.backend.engine()),
                          readback_(context.backend),
                          decoder_(std::move(decoder))
                    {

                    }

                    /** @brief Traces the model, compiles the step and binds the decoder. */
                    [[nodiscard]] Status compile(const ValidationContext& context)
                    {
                        const std::int64_t rows = dataset_->batch_size();
                        SA_TRY_ASSIGN(const Shape batch_shape,
                                      Train::batch_shape(rows, dataset_->sample_shape()));
                        SA_TRY_ASSIGN(const std::unique_ptr<Train::OutputStage> stage,
                                      decoder_->make_output_stage(context.model_spec));
                        SA_TRY_ASSIGN(Train::TracedStep traced,
                                      context.setup.trace_inference(batch_shape, *stage));
                        traced_.emplace(std::move(traced));
                        SA_TRY_ASSIGN(step_, Train::EvaluationStep::make(
                                                 context.backend, *traced_, context.setup.state(),
                                                 pool_));

                        const std::vector<NN::ModelOutputs::Entry>& outputs =
                            traced_->outputs.all();
                        return decoder_->bind(context.model_spec,
                                              SushiRuntime::span<const NN::ModelOutputs::Entry>(
                                                  outputs.data(), outputs.size()),
                                              *step_, rows, readback_);
                    }

                    /** @brief Returns the mAP of the boxes of every batch. */
                    [[nodiscard]] Result<Train::Metrics> measure() override
                    {
                        // Every box above the validation confidence counts, as the reference does.
                        Vision::Inference::DetectOptions options;
                        options.score_threshold = Vision::Detect::K_VALIDATION_CONFIDENCE;
                        options.confidence_floor = Vision::Detect::K_VALIDATION_CONFIDENCE;

                        metric_.clear();
                        for (std::size_t index = 0; index < dataset_->batch_count(); ++index)
                        {
                            SA_TRY(dataset_->read(index, batch_));
                            SA_TRY(step_->run_batch(batch_));
                            SA_TRY(readback_.refresh());
                            SA_TRY(decoder_->decode_raw(options, detections_));
                            SA_TRY(Vision::Training::truth_from_roles(batch_, truth_));
                            SA_TRY(Vision::Detect::add_batch(metric_, detections_, truth_));
                        }

                        const Vision::Detect::MetricsSummary summary = metric_.summarize();
                        Train::Metrics measured;
                        SA_TRY(measured.add({K_DETECTION_METRICS[0], summary.map50, false}));
                        SA_TRY(measured.add({K_DETECTION_METRICS[1], summary.map50_95, false}));
                        return measured;
                    }

                    /// @brief The batches measured.
                    std::unique_ptr<Data::Dataset> dataset_;

                    /// @brief The forward graph over the validation batch.
                    std::optional<Train::TracedStep> traced_;

                    /// @brief The pool that holds the tensors of the forward graph.
                    Graph::TensorPool pool_;

                    /// @brief The compiled forward step.
                    std::unique_ptr<Train::EvaluationStep> step_;

                    /// @brief The host copies of the outputs the decoder reads.
                    Vision::Inference::HostReadback readback_;

                    /// @brief Turns the outputs into boxes; declared after what it binds.
                    std::unique_ptr<Vision::Inference::DetectionDecoder> decoder_;

                    /// @brief Gathers the matches of one pass.
                    Vision::Detect::AveragePrecision metric_;

                    /// @brief The batch, the boxes and the truth, kept for their storage.
                    Data::Batch batch_;
                    std::vector<std::vector<float>> detections_;
                    Vision::Detect::GroundTruthBatch truth_;
            };

            /** @brief Returns the names a detection pass reports, whatever the objective. */
            [[nodiscard]] SushiRuntime::span<const std::string_view> detection_metric_names(
                const Train::Objective&)
            {
                return SushiRuntime::span<const std::string_view>(K_DETECTION_METRICS, 2);
            }

            /** @brief Builds the pass of an anchor run, whose first head states the classes. */
            [[nodiscard]] Result<std::unique_ptr<ValidationPass>> make_anchor_pass(
                const ValidationContext& context)
            {
                SA_TRY_ASSIGN(const Vision::Training::AnchorObjective objective,
                              Vision::Training::build_anchor_objective(
                                  context.setup.given(), context.spec.objective_attributes));
                return DetectionValidationPass::make(
                    context, objective.heads().front().options.num_classes,
                    Vision::Inference::make_anchor_detection_decoder());
            }

            /** @brief Builds the pass of an anchor-free run. */
            [[nodiscard]] Result<std::unique_ptr<ValidationPass>> make_free_pass(
                const ValidationContext& context)
            {
                SA_TRY_ASSIGN(const Vision::Training::FreeObjective objective,
                              Vision::Training::build_free_objective(
                                  context.setup.given(), context.spec.objective_attributes));
                return DetectionValidationPass::make(
                    context, objective.facts().classes,
                    Vision::Inference::make_free_detection_decoder());
            }

            /** @brief Builds the pass of a YOLOX run. */
            [[nodiscard]] Result<std::unique_ptr<ValidationPass>> make_yolox_pass(
                const ValidationContext& context)
            {
                SA_TRY_ASSIGN(const Vision::Training::YoloxObjective objective,
                              Vision::Training::build_yolox_objective(
                                  context.setup.given(), context.spec.objective_attributes));
                return DetectionValidationPass::make(
                    context, objective.facts().classes,
                    Vision::Inference::make_yolox_detection_decoder());
            }
        } // namespace

        ValidationForm anchor_validation_form() noexcept
        {
            return ValidationForm{&detection_metric_names, &make_anchor_pass};
        }

        ValidationForm free_validation_form() noexcept
        {
            return ValidationForm{&detection_metric_names, &make_free_pass};
        }

        ValidationForm yolox_validation_form() noexcept
        {
            return ValidationForm{&detection_metric_names, &make_yolox_pass};
        }
    } // namespace Apps
} // namespace SushiAI
