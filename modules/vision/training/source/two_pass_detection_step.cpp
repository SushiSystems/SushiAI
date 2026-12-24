/**************************************************************************/
/* two_pass_detection_step.cpp                                            */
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
 * @file two_pass_detection_step.cpp
 * @brief Implements TwoPassDetectionStep: the step up to the ports, the host stage and the rest.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/two_pass_detection_step.hpp>

#include <cstdint>
#include <string_view>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/profile/profile.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/tensor_shape.hpp>
#include <SushiAI/train/feed.hpp>

namespace SushiAI::Vision::Training
{
    namespace
    {
        /**
         * @brief Checks that the host can read or write @p tensor as @p elements floats.
         * @param what Names the tensor in the message.
         * @return Success, or Incompatible naming the dtype or both element counts.
         */
        [[nodiscard]] Status check_host_floats(const SushiBLAS::Tensor& tensor,
                                               std::int64_t elements, std::string_view what)
        {
            SA_FAIL_IF(tensor.dtype != DType::Float32, StatusCode::Incompatible,
                       "'{}' holds {}; the host stage of the two-pass step reads and writes "
                       "float32",
                       what, dtype_name(tensor.dtype));
            SA_FAIL_IF(static_cast<std::int64_t>(tensor.num_elements) != elements,
                       StatusCode::Incompatible,
                       "'{}' holds {} elements, but the host assignment describes {}", what,
                       static_cast<std::int64_t>(tensor.num_elements), elements);

            return Status();
        }

        /**
         * @brief Returns the first float32 element of @p tensor.
         * @return The value, or the failure of the copy.
         */
        [[nodiscard]] Result<double> first_of(const SushiBLAS::Tensor& tensor) noexcept
        {
            float value = 0.0f;
            SA_TRY(read_elements(tensor, 0, SushiRuntime::span<float>(&value, 1)));
            return static_cast<double>(value);
        }
    } // namespace

    Result<std::unique_ptr<TwoPassDetectionStep>> TwoPassDetectionStep::make(
        ExecutionBackend& backend, HostAssignment& host, Optim::GradientReduction reduction,
        const Train::TrainingGraph& built, Graph::TensorPool& training_pool,
        Optim::Optimizer& optimizer, std::vector<Train::BufferUpdateSlot> updates,
        Train::BatchStepOptions options) noexcept
    {
        SA_FAIL_IF(built.spec.inputs == Graph::K_NO_VALUE
                       || !training_pool.is_bound(built.spec.inputs),
                   StatusCode::InvalidDescription,
                   "The two-pass step needs the input leaf of its training graph bound in the "
                   "training pool; call Train::bind_parameters() on that pool first");
        SushiBLAS::Tensor& input = training_pool.tensor(built.spec.inputs);

        SA_TRY_ASSIGN(std::unique_ptr<TwoPassDetectionStep> step,
                      ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate,
                                                     [&]()
        {
            return std::unique_ptr<TwoPassDetectionStep>(
                new TwoPassDetectionStep(backend, host, training_pool, input, optimizer));
        }));

        SA_TRY_ASSIGN(options.step.host_stage, step->describe_host_stage(built));
        options.reduction = reduction;
        SA_TRY_ASSIGN(step->training_,
                      Train::make_batch_step(backend, built.graph, training_pool, optimizer,
                                             std::move(updates), std::move(options)));
        SA_TRY(step->resolve_tensors(built));

        return std::move(step);
    }

    TwoPassDetectionStep::TwoPassDetectionStep(ExecutionBackend& backend, HostAssignment& host,
                                               Graph::TensorPool& pool, SushiBLAS::Tensor& input,
                                               Optim::Optimizer& optimizer) noexcept
        : backend_(&backend),
          host_(&host),
          pool_(&pool),
          training_(),
          optimizer_(&optimizer),
          input_(&input)
    {

    }

    Result<Train::HostStage> TwoPassDetectionStep::describe_host_stage(
        const Train::TrainingGraph& built)
    {
        Train::HostStage stage;
        SA_TRY(::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                        [this, &built, &stage]() -> Status
        {
            for (const HostValue& port : host_->ports())
            {
                SA_TRY_ASSIGN(const Graph::ValueID id, built.outputs.at(port.name));
                port_ids_.push_back(id);
            }
            stage.reads = port_ids_;

            for (const HostValue& leaf : host_->leaves())
            {
                SA_FAIL_IF(!built.leaves.has(leaf.name), StatusCode::InvalidDescription,
                           "The training graph declares no leaf '{}'; build it with the "
                           "objective the host assignment is made for",
                           leaf.name);
                stage.writes.push_back(built.leaves.at(leaf.name));
            }

            return Status();
        }));

        return stage;
    }

    Status TwoPassDetectionStep::resolve_tensors(const Train::TrainingGraph& built)
    {
        return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                        [this, &built]() -> Status
        {
            const std::vector<HostValue>& ports = host_->ports();
            for (std::size_t port = 0; port < ports.size(); ++port)
            {
                SA_FAIL_IF(!pool_->is_bound(port_ids_[port]), StatusCode::InvalidDescription,
                           "The port '{}' has no tensor in the training pool", ports[port].name);
                const SushiBLAS::Tensor& tensor = pool_->tensor(port_ids_[port]);
                SA_TRY(check_host_floats(tensor, ports[port].elements, ports[port].name));
                ports_.push_back(&tensor);
            }
            port_values_.resize(ports.size());
            port_views_.resize(ports.size());

            for (const HostValue& leaf : host_->leaves())
            {
                const Graph::ValueID id = built.leaves.at(leaf.name);
                SA_FAIL_IF(!pool_->is_bound(id), StatusCode::InvalidDescription,
                           "The leaf '{}' has no tensor in the training pool; call "
                           "Train::bind_parameters() on that pool first",
                           leaf.name);
                SushiBLAS::Tensor& tensor = pool_->tensor(id);
                SA_TRY(check_host_floats(tensor, leaf.elements, leaf.name));
                leaves_.push_back(&tensor);
            }

            SA_FAIL_IF(!pool_->is_bound(built.spec.loss), StatusCode::InvalidDescription,
                       "The loss of the training graph has no tensor in the training pool");
            loss_ = &pool_->tensor(built.spec.loss);
            SA_TRY(check_host_floats(*loss_, 1, "the loss"));

            for (const NN::ModelOutputs::Entry& entry : built.metric_values.all())
            {
                SA_FAIL_IF(!pool_->is_bound(entry.second), StatusCode::InvalidDescription,
                           "The loss term '{}' has no tensor in the training pool", entry.first);
                const SushiBLAS::Tensor& tensor = pool_->tensor(entry.second);
                SA_TRY(check_host_floats(tensor, 1, entry.first));
                terms_.emplace_back(entry.first, &tensor);
            }

            return Status();
        });
    }

    Status TwoPassDetectionStep::feed_leaves(const Detect::GroundTruthBatch& truth)
    {
        return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Execute,
                                        [this, &truth]() -> Status
        {
            {
                SA_ZONE("host", "readback");
                for (std::size_t port = 0; port < ports_.size(); ++port)
                {
                    std::vector<float>& held = port_values_[port];
                    held.resize(static_cast<std::size_t>(ports_[port]->num_elements));
                    SA_TRY(read_elements(*ports_[port], 0,
                                         SushiRuntime::span<float>(held.data(), held.size())));
                    port_views_[port] =
                        SushiRuntime::span<const float>(held.data(), held.size());
                }
            }

            SA_TRY(host_->assign(SushiRuntime::span<const SushiRuntime::span<const float>>(
                                     port_views_.data(), port_views_.size()),
                                 truth));

            // The assignment opens its own "host.assign" zone, so this one only holds the writes.
            SA_ZONE("host", "assign");
            for (std::size_t leaf = 0; leaf < leaves_.size(); ++leaf)
            {
                staged_.resize(static_cast<std::size_t>(leaves_[leaf]->num_elements));
                SA_TRY(host_->write_leaf(
                    leaf, SushiRuntime::span<float>(staged_.data(), staged_.size())));
                SA_TRY(write_elements(*leaves_[leaf], 0, SushiRuntime::span<const float>(
                                                             staged_.data(), staged_.size())));
            }

            return Status();
        });
    }

    Result<StepLosses> TwoPassDetectionStep::read_losses() const noexcept
    {
        StepLosses losses;
        SA_TRY_ASSIGN(losses.total, first_of(*loss_));
        for (const auto& [name, tensor] : terms_)
        {
            StepTerm term;
            term.name = name;
            SA_TRY_ASSIGN(term.value, first_of(*tensor));
            losses.terms.push_back(std::move(term));
        }
        return Result<StepLosses>(std::move(losses));
    }

    Result<StepLosses> TwoPassDetectionStep::run(
        const SushiBLAS::Tensor& inputs, const Detect::GroundTruthBatch& truth) noexcept
    {
        SA_TRY(Train::check_feed(inputs, *input_, "inputs"));
        SA_TRY(host_->check(truth));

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

        // The ports are read before the rest of the step may reuse their storage.
        SA_ZONE("device", "run");
        SA_TRY(training_->run_staged([this, &truth]() -> Status
        {
            return feed_leaves(truth);
        }));

        // The loss and its terms are pinned values, so they hold this run's numbers.
        return read_losses();
    }

    Status TwoPassDetectionStep::apply_update() noexcept
    {
        return training_->update();
    }

    const Train::StagedBatchStep& TwoPassDetectionStep::training() const noexcept
    {
        return *training_;
    }

    std::size_t TwoPassDetectionStep::run_count() const noexcept
    {
        return training_->step().run_count();
    }

    Status TwoPassDetectionStep::restore_run_count(std::size_t count) noexcept
    {
        return training_->restore_run_count(count);
    }

    Result<Data::InputDescription> TwoPassDetectionStep::input_description() const noexcept
    {
        SA_TRY_ASSIGN(const Shape full, checked_shape_of(*input_));
        SA_FAIL_IF(full.rank() == 0, StatusCode::InvalidDescription,
                   "The input leaf of the two-pass step has no batch extent");

        const SushiRuntime::span<const std::int64_t> sample(
            full.data() + 1, static_cast<std::size_t>(full.rank()) - 1);

        return Data::InputDescription{Shape(sample), input_->dtype};
    }

    Optim::Optimizer& TwoPassDetectionStep::optimizer() noexcept
    {
        return *optimizer_;
    }

} // namespace SushiAI::Vision::Training
