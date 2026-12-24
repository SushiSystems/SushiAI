/**************************************************************************/
/* yolox_training_run.cpp                                                 */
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
 * @file yolox_training_run.cpp
 * @brief Implements the `yolox` run row, trained through TwoPassDetectionStep.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#include "vision_training_runs.hpp"

#include <cstdint>
#include <iostream>
#include <memory>
#include <utility>

#include <SushiLog/text/text_format.hpp>
#include <SushiLog/text/value_text.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/training/two_pass_detection_step.hpp>
#include <SushiAI/vision/training/yolox_host_assignment.hpp>
#include <SushiAI/vision/training/yolox_loss_terms.hpp>
#include <SushiAI/vision/training/yolox_objective.hpp>
#include <SushiAI/vision/training/yolox_objective_factory.hpp>

#include "detection_run.hpp"
#include "multi_scale_family.hpp"
#include "staged_family.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Trains YOLOX heads at each point of run_detection(). */
            class YoloxFamily final : public StagedFamily
            {
                public:
                    /** @brief Drives @p step over @p host, both of which the family owns. */
                    YoloxFamily(std::unique_ptr<Vision::Training::YoloxHostAssignment> host,
                                std::unique_ptr<Vision::Training::TwoPassDetectionStep> step) noexcept
                        : StagedFamily(*step, "ports"),
                          host_(std::move(host)),
                          step_(std::move(step))
                    {

                    }

                    /** @brief Returns the batch and the classes of the objective. */
                    [[nodiscard]] Vision::Training::DetectionRunSubject subject() const override
                    {
                        const Vision::Training::YoloxObjective& objective = host_->objective();

                        Vision::Training::DetectionRunSubject subject;
                        subject.run_name = "A YOLOX run";
                        subject.batch_origin = "ports were traced for";
                        subject.batch = objective.batch();
                        subject.classes = objective.facts().classes;
                        subject.reads_sample_weight = objective.reads_sample_weight();
                        return subject;
                    }

                    /** @brief Turns the L1 term on for the last epochs of the whole run. */
                    void enter_epoch(std::int64_t epoch_index,
                                     std::int64_t horizon) noexcept override
                    {
                        host_->set_l1(epoch_index
                                      >= horizon - host_->objective().settings().l1_epochs);
                    }

                    /** @brief Trains on @p batch and keeps its terms for the progress line. */
                    [[nodiscard]] Result<double> run_batch(
                        const Data::Batch& batch,
                        const Vision::Detect::GroundTruthBatch& truth) override
                    {
                        SA_TRY_ASSIGN(const Vision::Training::StepLosses losses,
                                      step_->run(batch.inputs, truth));
                        terms_ = Vision::Training::yolox_loss_terms(losses);
                        return terms_.total;
                    }

                    /** @brief Prints the loss and the terms of the last update of an epoch. */
                    void print_epoch(std::int64_t epoch, std::int64_t epochs,
                                     double rate) const override
                    {
                        std::cout << SushiLog::format_text(
                            "  epoch {}/{} loss {}   box {}   obj {}   class {}   l1 {}   "
                            "rate {}\n",
                            SushiLog::right(epoch, 3), SushiLog::left(epochs, 3),
                            SushiLog::fixed(terms_.total, 6), SushiLog::fixed(terms_.box, 6),
                            SushiLog::fixed(terms_.objectness, 6),
                            SushiLog::fixed(terms_.classes, 6), SushiLog::fixed(terms_.l1, 6),
                            SushiLog::general(rate, 6));
                    }

                private:
                    /// @brief Assigns the truth of the step; declared first, so it outlives it.
                    std::unique_ptr<Vision::Training::YoloxHostAssignment> host_;

                    /// @brief The step the family drives.
                    std::unique_ptr<Vision::Training::TwoPassDetectionStep> step_;

                    /// @brief The loss terms of the last batch.
                    Vision::Training::YoloxLossTerms terms_{};
            };

            /**
             * @brief Returns the family of a step of @p objective over @p graph.
             * @param update The update the step sums into; null compiles its own.
             * @return The family, or what YoloxHostAssignment::make() or
             *         TwoPassDetectionStep::make() refuses.
             */
            [[nodiscard]] Result<std::unique_ptr<DetectionFamily>> make_yolox_family(
                ExecutionBackend& backend, const PreparedRun& run,
                const Vision::Training::YoloxObjective& objective, DetectionGraph graph,
                const std::shared_ptr<Train::UpdatePlan>& update)
            {
                SA_TRY_ASSIGN(std::unique_ptr<Vision::Training::YoloxHostAssignment> host,
                              Vision::Training::YoloxHostAssignment::make(objective));
                SA_TRY_ASSIGN(
                    std::unique_ptr<Vision::Training::TwoPassDetectionStep> step,
                    Vision::Training::TwoPassDetectionStep::make(
                        backend, *host, Vision::Training::K_YOLOX_GRADIENT_REDUCTION, graph.built,
                        graph.pool, run.optimizer, std::move(graph.updates),
                        detection_step_options(run, update)));

                return std::unique_ptr<DetectionFamily>(
                    std::make_unique<YoloxFamily>(std::move(host), std::move(step)));
            }
        } // namespace

        Result<RunSummary> run_yolox(ExecutionBackend& backend, PreparedRun& run)
        {
            // The decoupled head starts its class and objectness biases when it is built.
            const MakeDetectionFamily make_family =
                [&backend, &run](DetectionGraph graph,
                                 const std::shared_ptr<Train::UpdatePlan>& update)
                -> Result<std::unique_ptr<DetectionFamily>>
            {
                SA_TRY_ASSIGN(const Vision::Training::YoloxObjective sized,
                              Vision::Training::build_yolox_objective(
                                  graph.given, run.spec.objective_attributes));

                return make_yolox_family(backend, run, sized, std::move(graph), update);
            };

            return run_detection_at_sizes(backend, run,
                                          Vision::Training::K_YOLOX_GRADIENT_REDUCTION,
                                          make_family);
        }

    } // namespace Apps
} // namespace SushiAI
