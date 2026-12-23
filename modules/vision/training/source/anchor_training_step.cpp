/**************************************************************************/
/* anchor_training_step.cpp                                               */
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
 * @file anchor_training_step.cpp
 * @brief Implements AnchorTrainingStep: the step up to its heads, the host deltas and the rest.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/anchor_training_step.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>

#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/profile/profile.hpp>
#include <SushiAI/shape/tensor_shape.hpp>
#include <SushiAI/train/batch_step_factory.hpp>
#include <SushiAI/train/feed.hpp>
#include <SushiAI/vision/detect/anchor/head_options.hpp>
#include <SushiAI/vision/training/detection_truth_check.hpp>

namespace SushiAI::Vision::Training
{
    namespace
    {
        /** @brief Returns the elements of a head's `[B, H, W, A * (5 + C)]` output. */
        [[nodiscard]] std::int64_t count_head_elements(const AnchorObjective& objective,
                                                       std::size_t head)
        {
            const AnchorHead& described = objective.heads()[head];
            const std::int64_t channels = Detect::Anchor::count_head_channels(
                described.options, objective.layout(), static_cast<std::int64_t>(head));

            return described.shape.batch * described.shape.height * described.shape.width
                 * channels;
        }

        /**
         * @brief Checks that the host can read or write @p tensor as @p elements floats.
         * @param what Names the tensor in the message.
         * @return Success, or Incompatible naming the dtype or both element counts.
         */
        [[nodiscard]] Status check_host_floats(const SushiBLAS::Tensor& tensor,
                                               std::int64_t elements, std::string_view what)
        {
            SA_FAIL_IF(tensor.dtype != DType::Float32, StatusCode::Incompatible,
                       "'{}' holds {}; the host stage of the anchor step reads and writes "
                       "float32",
                       what, dtype_name(tensor.dtype));
            SA_FAIL_IF(static_cast<std::int64_t>(tensor.num_elements) != elements,
                       StatusCode::Incompatible,
                       "'{}' holds {} elements, but the objective describes a head of {}", what,
                       static_cast<std::int64_t>(tensor.num_elements), elements);

            return Status();
        }
    } // namespace

    Result<std::unique_ptr<AnchorTrainingStep>> AnchorTrainingStep::make(
        ExecutionBackend& backend, const AnchorObjective& objective,
        const Train::TrainingGraph& built, Graph::TensorPool& training_pool,
        Optim::Optimizer& optimizer, std::vector<Train::BufferUpdateSlot> updates,
        Train::BatchStepOptions options) noexcept
    {
        SA_FAIL_IF(built.spec.inputs == Graph::K_NO_VALUE
                       || !training_pool.is_bound(built.spec.inputs),
                   StatusCode::InvalidDescription,
                   "The anchor step needs the input leaf of its training graph bound in the "
                   "training pool; call Train::bind_parameters() on that pool first");

        SushiBLAS::Tensor& input = training_pool.tensor(built.spec.inputs);
        const std::size_t head_count = objective.heads().size();

        SA_TRY_ASSIGN(std::unique_ptr<AnchorTrainingStep> step,
                      ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate,
                                                     [&]()
        {
            std::unique_ptr<AnchorTrainingStep> made(new AnchorTrainingStep(
                backend, objective, built.outputs, training_pool, input, optimizer));
            made->heads_.reserve(head_count);
            made->leaves_.reserve(head_count);
            made->deltas_.resize(head_count);
            made->outputs_view_.resize(head_count);
            made->outputs_host_.resize(head_count);
            return made;
        }));

        SA_TRY_ASSIGN(options.step.host_stage, step->describe_host_stage(built));
        const Train::HostStage stage = options.step.host_stage;

        options.reduction = objective.gradient_reduction();
        SA_TRY_ASSIGN(step->training_,
                      Train::make_batch_step(backend, built.graph, training_pool, optimizer,
                                             std::move(updates), std::move(options)));

        for (std::size_t head = 0; head < head_count; ++head)
            SA_TRY(step->resolve_head(head, stage));

        return std::move(step);
    }

    AnchorTrainingStep::AnchorTrainingStep(ExecutionBackend& backend, AnchorObjective objective,
                                           NN::ModelOutputs outputs, Graph::TensorPool& pool,
                                           SushiBLAS::Tensor& input,
                                           Optim::Optimizer& optimizer) noexcept
        : backend_(&backend),
          objective_(std::move(objective)),
          outputs_(std::move(outputs)),
          pool_(&pool),
          training_(),
          optimizer_(&optimizer),
          input_(&input),
          heads_(),
          leaves_(),
          deltas_(),
          outputs_view_(),
          outputs_host_(),
          cost_()
    {

    }

    Result<Train::HostStage> AnchorTrainingStep::describe_host_stage(
        const Train::TrainingGraph& built) const
    {
        Train::HostStage stage;
        SA_TRY(::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                        [this, &built, &stage]() -> Status
        {
            const std::vector<AnchorHead>& heads = objective_.heads();
            for (std::size_t head = 0; head < heads.size(); ++head)
            {
                SA_TRY_ASSIGN(const Graph::ValueID output, outputs_.at(heads[head].output));

                const std::string role = objective_.leaf_role(head);
                SA_FAIL_IF(!built.leaves.has(role), StatusCode::InvalidDescription,
                           "The training graph declares no leaf '{}'; build it with the "
                           "objective the anchor step is given",
                           role);

                stage.reads.push_back(output);
                stage.writes.push_back(built.leaves.at(role));
            }

            return Status();
        }));

        return stage;
    }

    Status AnchorTrainingStep::resolve_head(std::size_t head, const Train::HostStage& stage)
    {
        const AnchorHead& described = objective_.heads()[head];
        const std::int64_t elements = count_head_elements(objective_, head);

        const Graph::ValueID leaf_id = stage.writes[head];
        SA_FAIL_IF(!pool_->is_bound(leaf_id), StatusCode::InvalidDescription,
                   "The delta leaf of head '{}' has no tensor in the training pool; call "
                   "Train::bind_parameters() on that pool first",
                   described.output);

        const SushiBLAS::Tensor& output = pool_->tensor(stage.reads[head]);
        SA_TRY(check_host_floats(output, elements, described.output));

        SushiBLAS::Tensor& leaf = pool_->tensor(leaf_id);
        SA_TRY(check_host_floats(leaf, elements, described.output));

        // make() reserved both lists, so neither push allocates.
        heads_.push_back(&output);
        leaves_.push_back(&leaf);

        return Status();
    }

    Status AnchorTrainingStep::check_truth(const Detect::GroundTruthBatch& truth) const
    {
        const std::vector<AnchorHead>& heads = objective_.heads();

        SA_TRY(check_truth_layout(truth, heads.front().shape.batch, "heads were declared for"));
        SA_TRY(check_truth_weights(truth, objective_.reads_sample_weight()));

        for (const AnchorHead& head : heads)
            SA_TRY(check_truth_labels(truth, head.options.num_classes, head.output));

        return Status();
    }

    Status AnchorTrainingStep::feed_deltas(const Detect::GroundTruthBatch& truth)
    {
        return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                        [this, &truth]() -> Status
        {
            SA_ZONE("host", "assign");
            const std::vector<AnchorHead>& heads = objective_.heads();
            {
                SA_ZONE("host", "readback");
                for (std::size_t head = 0; head < heads.size(); ++head)
                {
                    const SushiBLAS::Tensor& output = *heads_[head];
                    std::vector<float>& values = outputs_host_[head];
                    values.resize(static_cast<std::size_t>(output.num_elements));
                    SA_TRY(read_elements(output, 0,
                                         SushiRuntime::span<float>(values.data(), values.size())));
                    outputs_view_[head] =
                        SushiRuntime::span<const float>(values.data(), values.size());
                }
            }

            SA_TRY_ASSIGN(cost_,
                          objective_.compute_deltas(
                              SushiRuntime::span<const SushiRuntime::span<const float>>(
                                  outputs_view_.data(), outputs_view_.size()),
                              truth,
                              SushiRuntime::span<Detect::Anchor::HeadDelta>(deltas_.data(),
                                                                            deltas_.size())));

            for (std::size_t head = 0; head < heads.size(); ++head)
            {
                const AnchorHead& described = heads[head];
                const std::size_t elements = outputs_view_[head].size();
                const Detect::Anchor::HeadDelta& delta = deltas_[head];

                SA_FATAL_IF(delta.delta.size() != elements,
                            "the delta of head '{}' holds {} values for a head of {}",
                            described.output, delta.delta.size(), elements);
                SA_TRY(write_elements(*leaves_[head], 0,
                                      SushiRuntime::span<const float>(delta.delta.data(),
                                                                      delta.delta.size())));
            }

            return Status();
        });
    }

    Result<Detect::Anchor::HeadCost> AnchorTrainingStep::run(
        const SushiBLAS::Tensor& inputs, const Detect::GroundTruthBatch& truth) noexcept
    {
        SA_TRY(Train::check_feed(inputs, *input_, "inputs"));
        SA_TRY(check_truth(truth));

        {
            SA_ZONE("copy", "input");
            SA_TRY(::SushiAI::Detail::record_and_run(
                *backend_, [this, &inputs](SushiBLAS::TaskRecorder& recorder) -> Status
            {
                SushiBLAS::BLASOps blas(recorder);
                blas.copy(inputs, *input_);
                return Status();
            }));
        }

        // The deltas come from the heads of the pass the rest of the step differentiates.
        {
            SA_ZONE("device", "run");
            SA_TRY(training_->run_staged(
                [this, &truth]() { return feed_deltas(truth); }));
        }

        return cost_;
    }

    Result<const SushiBLAS::Tensor*> AnchorTrainingStep::output(std::string_view name) const noexcept
    {
        SA_TRY_ASSIGN(const Graph::ValueID id, outputs_.at(name));

        return &pool_->tensor(id);
    }

    SushiRuntime::span<const Detect::Anchor::HeadDelta> AnchorTrainingStep::deltas()
        const noexcept
    {
        return SushiRuntime::span<const Detect::Anchor::HeadDelta>(deltas_.data(),
                                                                   deltas_.size());
    }

    Status AnchorTrainingStep::apply_update() noexcept
    {
        return training_->update();
    }

    const Train::StagedBatchStep& AnchorTrainingStep::training() const noexcept
    {
        return *training_;
    }

    std::size_t AnchorTrainingStep::run_count() const noexcept
    {
        return training_->step().run_count();
    }

    Status AnchorTrainingStep::restore_run_count(std::size_t count) noexcept
    {
        return training_->restore_run_count(count);
    }

    Result<Data::InputDescription> AnchorTrainingStep::input_description() const noexcept
    {
        SA_TRY_ASSIGN(const Shape full, checked_shape_of(*input_));
        SA_FAIL_IF(full.rank() == 0, StatusCode::InvalidDescription,
                   "The input leaf of the anchor step has no batch extent");

        const SushiRuntime::span<const std::int64_t> sample(
            full.data() + 1, static_cast<std::size_t>(full.rank()) - 1);

        return Data::InputDescription{Shape(sample), input_->dtype};
    }

    const AnchorObjective& AnchorTrainingStep::objective() const noexcept
    {
        return objective_;
    }

    Optim::Optimizer& AnchorTrainingStep::optimizer() noexcept
    {
        return *optimizer_;
    }

} // namespace SushiAI::Vision::Training
