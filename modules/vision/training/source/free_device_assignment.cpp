/**************************************************************************/
/* free_device_assignment.cpp                                             */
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
 * @file free_device_assignment.cpp
 * @brief Implements FreeDeviceAssignment.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/free_device_assignment.hpp>

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>

#include <SushiRuntime/report/run_report.hpp>

#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/execution/step_tasks.hpp>
#include <SushiAI/profile/profile.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/training/free_host_assignment.hpp>

#include "device_truth.hpp"
#include "free_device_stage.hpp"

namespace SushiAI::Vision::Training
{
    namespace
    {
        /** @brief Holds the least box slots of an image a recording has. */
        constexpr std::size_t K_LEAST_SLOTS = 64;

        /** @brief Returns the slots of a recording that holds @p boxes boxes per image. */
        std::size_t slots_for(std::size_t boxes) noexcept
        {
            std::size_t slots = K_LEAST_SLOTS;
            while (slots < boxes)
                slots *= 2;
            return slots;
        }
    } // namespace

    /** @brief Keeps one recording of the assignment and replays it for each batch. */
    class FreeDeviceAssignment::Program final
    {
        public:
            /** @brief Takes the description of the ports, the leaves and the branch weights. */
            explicit Program(std::unique_ptr<FreeHostAssignment> described) noexcept
                : described_(std::move(described))
            {

            }

            /** @brief Returns what names the ports and the leaves. */
            [[nodiscard]] FreeHostAssignment& described() noexcept { return *described_; }

            /** @brief Returns what names the ports and the leaves. */
            [[nodiscard]] const FreeHostAssignment& described() const noexcept
            {
                return *described_;
            }

            /** @brief Builds one stage per copy of the head over the tensors of a step. */
            [[nodiscard]] Status bind(ExecutionBackend& backend,
                                      SushiRuntime::span<const SushiBLAS::Tensor* const> ports,
                                      SushiRuntime::span<SushiBLAS::Tensor* const> leaves);

            /** @brief Writes @p truth, replays the kernels and checks what they found. */
            [[nodiscard]] Status assign(const Detect::GroundTruthBatch& truth);

            /** @brief Has the next assign() write the branch weights again. */
            void renew_weights() noexcept { weights_written_ = false; }

        private:
            /** @brief Records the kernels of every stage for @p slots boxes per image. */
            [[nodiscard]] Status record(std::size_t slots);

            /** @brief Writes the leaves that belong to no stage: the projection and the weights. */
            [[nodiscard]] Status write_host_leaves();

            /// @brief Names the ports and the leaves, checks a truth and holds the weights.
            std::unique_ptr<FreeHostAssignment> described_;

            /// @brief Makes the recording; not owned, null before bind().
            ExecutionBackend* backend_ = nullptr;

            /// @brief Points at the tensor of each leaf no stage writes, with its index.
            std::vector<std::pair<std::size_t, SushiBLAS::Tensor*>> host_leaves_;

            /// @brief Holds the truth the kernels read.
            DeviceTruth truth_;

            /// @brief Holds one stage per copy of the head.
            std::vector<std::unique_ptr<FreeDeviceStage>> stages_;

            /// @brief Holds the recording; declared last, so it is dropped before its tensors.
            std::unique_ptr<StepTasks> tasks_;

            /// @brief Holds whether host_leaves_ hold the current weights.
            bool weights_written_ = false;
    };

    Status FreeDeviceAssignment::Program::bind(
        ExecutionBackend& backend, SushiRuntime::span<const SushiBLAS::Tensor* const> ports,
        SushiRuntime::span<SushiBLAS::Tensor* const> leaves)
    {
        const std::vector<HostValue>& port_names = described_->ports();
        const std::vector<HostValue>& leaf_names = described_->leaves();
        SA_FAIL_IF(ports.size() != port_names.size() || leaves.size() != leaf_names.size(),
                   StatusCode::InvalidDescription,
                   "the anchor-free assignment describes {} ports and {} leaves; got {} and {} "
                   "tensors",
                   port_names.size(), leaf_names.size(), ports.size(), leaves.size());

        NamedPorts named_ports;
        for (std::size_t port = 0; port < ports.size(); ++port)
            named_ports.emplace(port_names[port].name, ports[port]);
        NamedLeaves named_leaves;
        for (std::size_t leaf = 0; leaf < leaves.size(); ++leaf)
            named_leaves.emplace(leaf_names[leaf].name, leaves[leaf]);

        tasks_.reset();
        stages_.clear();
        backend_ = &backend;
        const FreeObjective& objective = described_->objective();
        for (const FreeBranch branch : {FreeBranch::OneToMany, FreeBranch::OneToOne})
        {
            if (branch == FreeBranch::OneToOne && !objective.facts().has_one_to_one)
                continue;

            SA_TRY_ASSIGN(std::unique_ptr<FreeDeviceStage> stage,
                          FreeDeviceStage::make(backend.engine(), objective, branch, named_ports,
                                                named_leaves));
            stages_.push_back(std::move(stage));
        }

        for (const FreeLeaf& leaf : objective.stage_leaves())
            named_leaves.erase(leaf.role);
        host_leaves_.clear();
        for (std::size_t leaf = 0; leaf < leaves.size(); ++leaf)
        {
            if (named_leaves.count(leaf_names[leaf].name) != 0)
                host_leaves_.emplace_back(leaf, leaves[leaf]);
        }
        weights_written_ = false;
        return Status();
    }

    Status FreeDeviceAssignment::Program::record(std::size_t slots)
    {
        tasks_.reset();
        SushiBLAS::Engine& engine = backend_->engine();
        const auto images = static_cast<std::size_t>(described_->objective().batch());
        SA_TRY(truth_.allocate(engine, images, slots));
        for (const std::unique_ptr<FreeDeviceStage>& stage : stages_)
            SA_TRY(stage->resize(engine, slots));

        SA_TRY_ASSIGN(std::unique_ptr<StepTasks> tasks, backend_->make_tasks());
        SA_TRY(tasks->set_label("free_device_assignment"));
        SA_TRY(::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Record,
                                        [this, &tasks]() -> Status
        {
            for (const std::unique_ptr<FreeDeviceStage>& stage : stages_)
                stage->record(tasks->recorder(), truth_);
            return Status();
        }));
        SA_TRY(tasks->refusal());
        tasks->expect_many_replays();
        SA_TRY(tasks->seal());

        tasks_ = std::move(tasks);
        return Status();
    }

    Status FreeDeviceAssignment::Program::write_host_leaves()
    {
        for (const auto& [leaf, tensor] : host_leaves_)
        {
            std::vector<float> values(static_cast<std::size_t>(tensor->num_elements));
            SA_TRY(described_->write_leaf(leaf, values));
            SA_TRY(write_elements(*tensor, values));
        }
        weights_written_ = true;
        return Status();
    }

    Status FreeDeviceAssignment::Program::assign(const Detect::GroundTruthBatch& truth)
    {
        SA_FAIL_IF(backend_ == nullptr, StatusCode::InvalidDescription,
                   "the anchor-free assignment was run before bind() gave it its tensors");

        const auto boxes = static_cast<std::size_t>(truth.max_boxes);
        if (!tasks_ || boxes > truth_.slots())
            SA_TRY(record(slots_for(boxes)));
        if (!weights_written_)
            SA_TRY(write_host_leaves());
        SA_TRY(truth_.write(truth));

        SushiRuntime::RunReport report;
        SA_TRY(tasks_->replay(report));
        for (const std::unique_ptr<FreeDeviceStage>& stage : stages_)
            SA_TRY(stage->check_ports());

        return Status();
    }

    Result<std::unique_ptr<FreeDeviceAssignment>> FreeDeviceAssignment::make(
        const FreeObjective& objective) noexcept
    {
        SA_TRY_ASSIGN(std::unique_ptr<FreeHostAssignment> described,
                      FreeHostAssignment::make(objective));

        return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<FreeDeviceAssignment>(
                new FreeDeviceAssignment(std::make_unique<Program>(std::move(described))));
        });
    }

    FreeDeviceAssignment::FreeDeviceAssignment(std::unique_ptr<Program> program) noexcept
        : program_(std::move(program))
    {

    }

    FreeDeviceAssignment::~FreeDeviceAssignment() = default;

    const std::vector<HostValue>& FreeDeviceAssignment::ports() const noexcept
    {
        return program_->described().ports();
    }

    const std::vector<HostValue>& FreeDeviceAssignment::leaves() const noexcept
    {
        return program_->described().leaves();
    }

    Status FreeDeviceAssignment::check(const Detect::GroundTruthBatch& truth) const noexcept
    {
        return program_->described().check(truth);
    }

    Status FreeDeviceAssignment::bind(ExecutionBackend& backend,
                                      SushiRuntime::span<const SushiBLAS::Tensor* const> ports,
                                      SushiRuntime::span<SushiBLAS::Tensor* const> leaves) noexcept
    {
        return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                        [this, &backend, ports, leaves]() -> Status
        {
            return program_->bind(backend, ports, leaves);
        });
    }

    Status FreeDeviceAssignment::assign(const Detect::GroundTruthBatch& truth) noexcept
    {
        SA_ZONE("host", "assign");
        return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Execute,
                                        [this, &truth]() -> Status
        {
            return program_->assign(truth);
        });
    }

    const FreeObjective& FreeDeviceAssignment::objective() const noexcept
    {
        return program_->described().objective();
    }

    void FreeDeviceAssignment::set_one_to_many_weight(float weight) noexcept
    {
        program_->described().set_one_to_many_weight(weight);
        program_->renew_weights();
    }

    float FreeDeviceAssignment::one_to_many_weight() const noexcept
    {
        return program_->described().one_to_many_weight();
    }

} // namespace SushiAI::Vision::Training
