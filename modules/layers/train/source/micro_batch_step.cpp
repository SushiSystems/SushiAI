/**************************************************************************/
/* micro_batch_step.cpp                                                   */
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
 * @file micro_batch_step.cpp
 * @brief Implements MicroBatchStep.
 * @author Mustafa Garip
 */

#include <SushiAI/train/micro_batch_step.hpp>

#include <string_view>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/graph/node_range.hpp>
#include <SushiAI/graph/step_recording.hpp>
#include <SushiAI/optim/loss_scaler.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Holds the label of the plan that applies the update. */
            constexpr std::string_view K_UPDATE_LABEL = "train.update";

            /** @brief Writes the loss scale of the optimizer's scaler before each batch. */
            class LossScaleFeed final : public Graph::StepRecorder
            {
                public:
                    /** @brief Stores @p optimizer, whose scaler is read at every replay. */
                    explicit LossScaleFeed(const Optim::Optimizer& optimizer) noexcept
                        : optimizer_(&optimizer)
                    {

                    }

                    /** @brief Records no task. */
                    [[nodiscard]] Result<std::size_t> record_into_step(
                        const Graph::StepRecording&) override
                    {
                        return std::size_t{0};
                    }

                    /** @brief Copies the scale of the attached scaler into its factor. */
                    void before_replay() override
                    {
                        Optim::LossScaler* const scaler = optimizer_->loss_scaler();
                        if (scaler != nullptr)
                            scaler->before_replay();
                    }

                private:
                    /// @brief The optimizer whose scaler holds the scale; not owned.
                    const Optim::Optimizer* optimizer_;
            };

            /**
             * @brief Checks that the update of @p optimizer can be a plan of its own.
             * @return Success, or InvalidDescription for an optimizer whose update is not
             *         replay invariant.
             */
            [[nodiscard]] Status check_update_plan(const Optim::Optimizer& optimizer)
            {
                SA_FAIL_IF(!optimizer.is_replay_invariant(), StatusCode::InvalidDescription,
                           "This optimizer's update is recorded as separate operations whose "
                           "scalars are baked in at record time, so it cannot be the update "
                           "plan of a micro-batch step. Use Optim::UpdateKernel::Fused.");
                return Status();
            }
        } // namespace

        MicroBatchStep::MicroBatchStep(std::unique_ptr<Optim::GradientAccumulator> accumulator,
                                       std::unique_ptr<Graph::StepRecorder> scale_feed) noexcept
            : accumulator_(std::move(accumulator)),
              scale_feed_(std::move(scale_feed)),
              batch_recorders_(),
              update_recorders_(),
              batch_(),
              update_()
        {

        }

        Result<std::unique_ptr<MicroBatchStep>> MicroBatchStep::make(
            ExecutionBackend& backend, const Graph::Graph& graph, Graph::TensorPool& pool,
            Optim::Optimizer& optimizer, std::vector<BufferUpdateSlot> updates,
            MicroBatchStepOptions options) noexcept
        {
            SA_TRY(check_update_plan(optimizer));

            const std::vector<Optim::ParameterSlot>& slots = optimizer.parameters();
            SA_TRY_ASSIGN(std::unique_ptr<Optim::GradientAccumulator> accumulator,
                          Optim::GradientAccumulator::make(
                              backend, SushiRuntime::span<const Optim::ParameterSlot>(
                                           slots.data(), slots.size())));

            SA_TRY_ASSIGN(std::unique_ptr<MicroBatchStep> step,
                          ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate,
                                                         [&]()
            {
                std::unique_ptr<Graph::StepRecorder> feed(new LossScaleFeed(optimizer));
                return std::unique_ptr<MicroBatchStep>(
                    new MicroBatchStep(std::move(accumulator), std::move(feed)));
            }));

            // The scale is written before the sums are recorded, so it leads the batch's work.
            SA_TRY(step->batch_recorders_.add(*step->scale_feed_));
            SA_TRY(step->batch_recorders_.add(step->accumulator_->summing()));

            // The release leads, so every later member reads the mean of the batches.
            SA_TRY(step->update_recorders_.add(step->accumulator_->releasing()));
            if (options.before_update != nullptr)
                SA_TRY(step->update_recorders_.add(*options.before_update));
            SA_TRY(step->update_recorders_.add(optimizer));
            if (options.after_update != nullptr)
                SA_TRY(step->update_recorders_.add(*options.after_update));

            TrainingStepOptions batch_options;
            batch_options.optimizer_placement = OptimizerPlacement::Deferred;
            batch_options.fusion_selector = options.fusion_selector;
            batch_options.host_stage = std::move(options.host_stage);
            batch_options.before_update = &step->batch_recorders_;
            SA_TRY_ASSIGN(std::unique_ptr<TrainingStep> batch,
                          TrainingStep::make(backend, graph, pool, optimizer,
                                             std::move(updates), std::move(batch_options)));
            step->batch_ = std::move(batch);

            // The update lowers no node: its plan holds the trailing work alone.
            const Graph::NodeRange no_nodes{static_cast<Graph::NodeID>(graph.node_count()),
                                            Graph::K_NO_NODE};
            SA_TRY_ASSIGN(std::unique_ptr<Graph::CompiledStep> update,
                          Graph::CompiledStep::compile(backend, graph, pool,
                                                       &step->update_recorders_,
                                                       options.fusion_selector, no_nodes,
                                                       K_UPDATE_LABEL));
            step->update_ = std::move(update);

            return std::move(step);
        }

        Status MicroBatchStep::run() noexcept
        {
            return batch_->run();
        }

        Status MicroBatchStep::update() noexcept
        {
            SA_FAIL_IF(accumulator_->pending() == 0, StatusCode::InvalidDescription,
                       "No batch has run since the last update, so the micro-batch step has "
                       "no gradient to apply");
            return update_->run();
        }
    } // namespace Train
} // namespace SushiAI
