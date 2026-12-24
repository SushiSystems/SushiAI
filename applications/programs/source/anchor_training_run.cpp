/**************************************************************************/
/* anchor_training_run.cpp                                                */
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
 * @file anchor_training_run.cpp
 * @brief Implements the `anchor` run row, trained through AnchorTrainingStep.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "The run table".
 */

#include "vision_training_runs.hpp"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>
#include <SushiLog/text/text_format.hpp>
#include <SushiLog/text/value_text.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/train/training_step.hpp>
#include <SushiAI/vision/detect/anchor/anchor_task.hpp>
#include <SushiAI/vision/detect/anchor/head_cost.hpp>
#include <SushiAI/vision/training/anchor_bias_init.hpp>
#include <SushiAI/vision/training/anchor_objective.hpp>
#include <SushiAI/vision/training/anchor_objective_factory.hpp>
#include <SushiAI/vision/training/anchor_training_step.hpp>

#include "detection_run.hpp"
#include "multi_scale_family.hpp"
#include "run_start.hpp"
#include "staged_family.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Trains anchor heads at each point of run_detection(). */
            class AnchorFamily final : public StagedFamily
            {
                public:
                    /** @brief Drives @p step, which the family owns. */
                    explicit AnchorFamily(
                        std::unique_ptr<Vision::Training::AnchorTrainingStep> step) noexcept
                        : StagedFamily(*step, "heads"), step_(std::move(step))
                    {

                    }

                    /** @brief Returns the batch and the classes the first head fixes. */
                    [[nodiscard]] Vision::Training::DetectionRunSubject subject() const override
                    {
                        const Vision::Training::AnchorHead& head =
                            step_->objective().heads().front();

                        Vision::Training::DetectionRunSubject subject;
                        subject.run_name = "An anchor run";
                        subject.batch_origin = "heads were declared for";
                        subject.batch = head.shape.batch;
                        subject.classes = head.options.num_classes;
                        subject.reads_sample_weight = step_->objective().reads_sample_weight();
                        return subject;
                    }

                    /** @brief Trains on @p batch and keeps its cost for the progress line. */
                    [[nodiscard]] Result<double> run_batch(
                        const Data::Batch& batch,
                        const Vision::Detect::GroundTruthBatch& truth) override
                    {
                        SA_TRY_ASSIGN(cost_, step_->run(batch.inputs, truth));
                        return static_cast<double>(cost_.total);
                    }

                    /** @brief Prints the cost and the rate of the last update of an epoch. */
                    void print_epoch(std::int64_t epoch, std::int64_t epochs,
                                     double rate) const override
                    {
                        std::cout << SushiLog::format_text(
                            "  epoch {}/{} loss {}   box {}   rate {}\n",
                            SushiLog::right(epoch, 3), SushiLog::left(epochs, 3),
                            SushiLog::fixed(cost_.total, 6), SushiLog::fixed(cost_.box, 6),
                            SushiLog::general(rate, 6));
                    }

                private:
                    /// @brief The step the family drives.
                    std::unique_ptr<Vision::Training::AnchorTrainingStep> step_;

                    /// @brief The cost of the last batch.
                    Vision::Detect::Anchor::HeadCost cost_{};
            };

            /**
             * @brief Starts the objectness and class biases of every anchor head of @p run from
             *        the stride of its level, as Ultralytics' YOLOv5 does.
             * @return The failure of the model or task read, of the head lookup or of the write.
             */
            [[nodiscard]] Status start_anchor_biases(PreparedRun& run)
            {
                SA_TRY_ASSIGN(const Config::ModelSpec model,
                              Config::load_model(run.spec.model_path));
                SA_TRY_ASSIGN(const Vision::Detect::Anchor::AnchorTask task,
                              Vision::Detect::Anchor::read_anchor_task(run.given.task));
                SA_TRY_ASSIGN(const std::vector<Vision::Training::AnchorBiasHead> heads,
                              Vision::Training::derive_anchor_bias_heads(
                                  model, run.given.input_sample, task, run.given.outputs));
                return Vision::Training::initialize_anchor_biases(task, heads, run.state,
                                                                  run.spec.fresh_weights);
            }

            /**
             * @brief Returns the family of a step of @p objective over @p graph.
             * @param update The update the step sums into; null compiles its own.
             * @return The family, or what AnchorTrainingStep::make() refuses.
             */
            [[nodiscard]] Result<std::unique_ptr<DetectionFamily>> make_anchor_family(
                ExecutionBackend& backend, const PreparedRun& run,
                const Vision::Training::AnchorObjective& objective, DetectionGraph graph,
                const std::shared_ptr<Train::UpdatePlan>& update)
            {
                SA_TRY_ASSIGN(
                    std::unique_ptr<Vision::Training::AnchorTrainingStep> step,
                    Vision::Training::AnchorTrainingStep::make(
                        backend, objective, graph.built, graph.pool, run.optimizer,
                        std::move(graph.updates), detection_step_options(run, update)));

                return std::unique_ptr<DetectionFamily>(
                    std::make_unique<AnchorFamily>(std::move(step)));
            }

        } // namespace

        Result<RunSummary> run_anchor(ExecutionBackend& backend, PreparedRun& run)
        {
            // The registry returns the interface; the step takes the type behind it.
            SA_TRY_ASSIGN(const Vision::Training::AnchorObjective objective,
                          Vision::Training::build_anchor_objective(
                              run.given, run.spec.objective_attributes));

            // Only the first phase of a new run starts biases; a later one keeps the trained.
            if (draws_new_weights(run.spec) && run.from_epoch == 1)
            {
                SA_TRY(start_anchor_biases(run));
            }

            const MakeDetectionFamily make_family =
                [&backend, &run](DetectionGraph graph,
                                 const std::shared_ptr<Train::UpdatePlan>& update)
                -> Result<std::unique_ptr<DetectionFamily>>
            {
                SA_TRY_ASSIGN(const Vision::Training::AnchorObjective sized,
                              Vision::Training::build_anchor_objective(
                                  graph.given, run.spec.objective_attributes));

                return make_anchor_family(backend, run, sized, std::move(graph), update);
            };

            return run_detection_at_sizes(backend, run, objective.gradient_reduction(),
                                          make_family);
        }

    } // namespace Apps
} // namespace SushiAI
