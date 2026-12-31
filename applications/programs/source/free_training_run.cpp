/**************************************************************************/
/* free_training_run.cpp                                                  */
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
 * @file free_training_run.cpp
 * @brief Implements the `anchor_free` run row, trained through TwoPassDetectionStep.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "The run table".
 */

#include "vision_training_runs.hpp"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <SushiLog/text/text_format.hpp>
#include <SushiLog/text/value_text.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/train/training_step.hpp>
#include <SushiAI/vision/detect/free/head_contract.hpp>
#include <SushiAI/vision/training/free_bias_init.hpp>
#include <SushiAI/vision/training/free_branch_weights.hpp>
#include <SushiAI/vision/training/free_device_assignment.hpp>
#include <SushiAI/vision/training/free_loss_terms.hpp>
#include <SushiAI/vision/training/free_objective.hpp>
#include <SushiAI/vision/training/free_objective_factory.hpp>
#include <SushiAI/vision/training/two_pass_detection_step.hpp>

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
            /** @brief Trains anchor-free heads at each point of run_detection(). */
            class FreeFamily final : public StagedFamily
            {
                public:
                    /** @brief Drives @p step over @p targets, both of which the family owns. */
                    FreeFamily(std::unique_ptr<Vision::Training::FreeDeviceAssignment> targets,
                               std::unique_ptr<Vision::Training::TwoPassDetectionStep> step) noexcept
                        : StagedFamily(*step, "ports"),
                          targets_(std::move(targets)),
                          step_(std::move(step))
                    {

                    }

                    /** @brief Returns the batch and the classes of the objective. */
                    [[nodiscard]] Vision::Training::DetectionRunSubject subject() const override
                    {
                        const Vision::Training::FreeObjective& objective = targets_->objective();

                        Vision::Training::DetectionRunSubject subject;
                        subject.run_name = "An anchor-free run";
                        subject.batch_origin = "ports were traced for";
                        subject.batch = objective.batch();
                        subject.classes = objective.facts().classes;
                        subject.reads_sample_weight = objective.reads_sample_weight();
                        return subject;
                    }

                    /** @brief Sets the one-to-many weight of the epoch over the whole run. */
                    void enter_epoch(std::int64_t epoch_index,
                                     std::int64_t horizon) noexcept override
                    {
                        targets_->set_one_to_many_weight(Vision::Training::one_to_many_weight(
                            targets_->objective().branch_weights(), epoch_index, horizon));
                    }

                    /** @brief Trains on @p batch and keeps its terms for the progress line. */
                    [[nodiscard]] Result<double> run_batch(
                        const Data::Batch& batch,
                        const Vision::Detect::GroundTruthBatch& truth) override
                    {
                        SA_TRY_ASSIGN(const Vision::Training::StepLosses losses,
                                      step_->run(batch.inputs, truth));
                        terms_ = Vision::Training::free_loss_terms(losses);
                        return terms_.total;
                    }

                    /** @brief Prints the loss and the terms of the last update of an epoch. */
                    void print_epoch(std::int64_t epoch, std::int64_t epochs,
                                     double rate) const override
                    {
                        std::cout << SushiLog::format_text(
                            "  epoch {}/{} loss {}   box {}   class {}   dfl {}   rate {}\n",
                            SushiLog::right(epoch, 3), SushiLog::left(epochs, 3),
                            SushiLog::fixed(terms_.total, 6), SushiLog::fixed(terms_.box, 6),
                            SushiLog::fixed(terms_.classes, 6),
                            SushiLog::fixed(terms_.distribution, 6),
                            SushiLog::general(rate, 6));
                    }

                private:
                    /// @brief Assigns the truth of the step; declared first, so it outlives it.
                    std::unique_ptr<Vision::Training::FreeDeviceAssignment> targets_;

                    /// @brief The step the family drives.
                    std::unique_ptr<Vision::Training::TwoPassDetectionStep> step_;

                    /// @brief The loss terms of the last batch.
                    Vision::Training::FreeLossTerms terms_{};
            };

            /**
             * @brief Returns the dotted name the detect row's state hangs under, found as the
             *        one entry that ends in the first one-to-many box bias.
             * @return The prefix, empty for a detect row at the root, or InvalidDescription
             *         when no entry or more than one ends so.
             */
            [[nodiscard]] Result<std::string> find_free_head_prefix(const NN::ModelState& state)
            {
                const std::string suffix =
                    std::string(Vision::Detect::Free::K_DETECT_BOX_BRANCH) + ".0."
                    + std::to_string(Vision::Detect::Free::K_DETECT_LAST_CONV_INDEX) + ".bias";

                std::vector<std::string> found;
                for (const NN::StateEntry& entry : state.entries())
                {
                    const std::string& name = entry.name;
                    if (name == suffix)
                        found.emplace_back();
                    else if (name.size() > suffix.size() + 1
                             && name.compare(name.size() - suffix.size(), suffix.size(), suffix)
                                    == 0
                             && name[name.size() - suffix.size() - 1] == '.')
                        found.push_back(name.substr(0, name.size() - suffix.size() - 1));
                }

                SA_FAIL_IF(found.size() != 1, StatusCode::InvalidDescription,
                           "the model state holds {} entries ending in '{}'; an anchor-free "
                           "model holds one detect row",
                           found.size(), suffix);
                return found.front();
            }

            /**
             * @brief Returns the family of a step of @p objective over @p graph.
             * @param update The update the step sums into; null compiles its own.
             * @return The family, or what FreeDeviceAssignment::make() or
             *         TwoPassDetectionStep::make() refuses.
             */
            [[nodiscard]] Result<std::unique_ptr<DetectionFamily>> make_free_family(
                ExecutionBackend& backend, const PreparedRun& run,
                const Vision::Training::FreeObjective& objective, DetectionGraph graph,
                const std::shared_ptr<Train::UpdatePlan>& update)
            {
                SA_TRY_ASSIGN(std::unique_ptr<Vision::Training::FreeDeviceAssignment> targets,
                              Vision::Training::FreeDeviceAssignment::make(objective));
                SA_TRY_ASSIGN(
                    std::unique_ptr<Vision::Training::TwoPassDetectionStep> step,
                    Vision::Training::TwoPassDetectionStep::make(
                        backend, *targets, Vision::Training::K_FREE_GRADIENT_REDUCTION,
                        graph.built, graph.pool, run.optimizer, std::move(graph.updates),
                        detection_step_options(run, update)));

                return std::unique_ptr<DetectionFamily>(
                    std::make_unique<FreeFamily>(std::move(targets), std::move(step)));
            }

        } // namespace

        Result<RunSummary> run_anchor_free(ExecutionBackend& backend, PreparedRun& run)
        {
            // The registry returns the interface; the step takes the type behind it.
            SA_TRY_ASSIGN(const Vision::Training::FreeObjective objective,
                          Vision::Training::build_free_objective(
                              run.given, run.spec.objective_attributes));

            // Only the first phase of a new run starts biases; a later one keeps the trained.
            if (draws_new_weights(run.spec) && run.from_epoch == 1)
            {
                SA_TRY_ASSIGN(const std::string prefix, find_free_head_prefix(run.state));
                SA_TRY(Vision::Training::initialize_free_biases(
                    objective.facts(), prefix, run.state, run.spec.fresh_weights));
            }

            const MakeDetectionFamily make_family =
                [&backend, &run](DetectionGraph graph,
                                 const std::shared_ptr<Train::UpdatePlan>& update)
                -> Result<std::unique_ptr<DetectionFamily>>
            {
                SA_TRY_ASSIGN(const Vision::Training::FreeObjective sized,
                              Vision::Training::build_free_objective(
                                  graph.given, run.spec.objective_attributes));

                return make_free_family(backend, run, sized, std::move(graph), update);
            };

            return run_detection_at_sizes(backend, run, Vision::Training::K_FREE_GRADIENT_REDUCTION,
                                          make_family);
        }

    } // namespace Apps
} // namespace SushiAI
