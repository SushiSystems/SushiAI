/**************************************************************************/
/* free_host_assignment.cpp                                               */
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
 * @file free_host_assignment.cpp
 * @brief Implements the host assignment of an anchor-free training step.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/free_host_assignment.hpp>

#include <utility>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/detect/free/distribution_expectation.hpp>
#include <SushiAI/vision/training/detection_truth_check.hpp>

namespace SushiAI::Vision::Training
{
    namespace
    {
        /** @brief Holds the box sides each position predicts a distribution for. */
        constexpr std::int64_t K_BOX_SIDES = 4;

        /** @brief Holds the ports of one level of one copy: boxes and scores. */
        constexpr std::size_t K_PORTS_PER_LEVEL = 2;
    } // namespace

    Result<std::unique_ptr<FreeHostAssignment>> FreeHostAssignment::make(
        const FreeObjective& objective) noexcept
    {
        std::vector<FreeBranch> copies = {FreeBranch::OneToMany};
        if (objective.facts().has_one_to_one)
            copies.push_back(FreeBranch::OneToOne);

        std::vector<FreeAssignmentStage> stages;
        for (const FreeBranch copy : copies)
        {
            SA_TRY_ASSIGN(FreeAssignmentStage stage,
                          FreeAssignmentStage::make(objective.facts(), objective.task(),
                                                    objective.batch(), copy,
                                                    objective.reads_sample_weight()));
            stages.push_back(std::move(stage));
        }

        return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<FreeHostAssignment>(
                new FreeHostAssignment(objective, std::move(stages)));
        });
    }

    FreeHostAssignment::FreeHostAssignment(const FreeObjective& objective,
                                           std::vector<FreeAssignmentStage> stages)
        : objective_(objective),
          stages_(std::move(stages)),
          one_to_many_weight_(objective.branch_weights().start)
    {
        views_.resize(objective_.facts().levels.size());
        list_ports();
        list_leaves();
    }

    void FreeHostAssignment::list_ports()
    {
        const FreeModelFacts& facts = objective_.facts();
        for (std::size_t copy = 0; copy < stages_.size(); ++copy)
        {
            for (const FreeLevelFacts& level : facts.levels)
            {
                const FreeLevelPorts& names = copy == 0 ? level.one_to_many : level.one_to_one;
                const std::int64_t rows = objective_.batch() * level.height * level.width;
                ports_.push_back(HostValue{names.boxes, rows * K_BOX_SIDES * facts.reg_max});
                ports_.push_back(HostValue{names.scores, rows * facts.classes});
            }
        }
    }

    void FreeHostAssignment::list_leaves()
    {
        for (std::size_t copy = 0; copy < stages_.size(); ++copy)
        {
            const std::vector<FreeLeaf>& held = stages_[copy].leaves();
            for (std::size_t index = 0; index < held.size(); ++index)
            {
                if (!objective_.reads_leaf(held[index].kind))
                    continue;
                leaves_.push_back(HostValue{held[index].role, held[index].shape.num_elements()});
                sources_.push_back(LeafSource{Source::Stage, copy, index});
            }
        }

        if (objective_.facts().reg_max > 1)
        {
            leaves_.push_back(
                HostValue{std::string(K_FREE_PROJECTION_ROLE), objective_.facts().reg_max});
            sources_.push_back(LeafSource{Source::Projection, 0, 0});
        }

        if (stages_.size() > 1)
        {
            leaves_.push_back(HostValue{std::string(K_FREE_ONE_TO_MANY_WEIGHT_ROLE), 1});
            sources_.push_back(LeafSource{Source::OneToManyWeight, 0, 0});
            leaves_.push_back(HostValue{std::string(K_FREE_ONE_TO_ONE_WEIGHT_ROLE), 1});
            sources_.push_back(LeafSource{Source::OneToOneWeight, 0, 0});
        }
    }

    const std::vector<HostValue>& FreeHostAssignment::ports() const noexcept
    {
        return ports_;
    }

    const std::vector<HostValue>& FreeHostAssignment::leaves() const noexcept
    {
        return leaves_;
    }

    Status FreeHostAssignment::check(const Detect::GroundTruthBatch& truth) const noexcept
    {
        SA_TRY(check_truth_layout(truth, objective_.batch(), "ports were traced for"));
        SA_TRY(check_truth_weights(truth, objective_.reads_sample_weight()));
        SA_TRY(check_truth_finite(truth));

        return check_truth_labels(truth, objective_.facts().classes, "the model");
    }

    Status FreeHostAssignment::assign(
        SushiRuntime::span<const SushiRuntime::span<const float>> ports,
        const Detect::GroundTruthBatch& truth) noexcept
    {
        SA_FAIL_IF(ports.size() != ports_.size(), StatusCode::InvalidDescription,
                   "the anchor-free assignment reads {} ports; got {}", ports_.size(),
                   ports.size());

        std::size_t port = 0;
        for (FreeAssignmentStage& stage : stages_)
        {
            for (FreeLevelViews& level : views_)
            {
                level.boxes = ports[port];
                level.scores = ports[port + 1];
                port += K_PORTS_PER_LEVEL;
            }
            SA_TRY(stage.assign(
                SushiRuntime::span<const FreeLevelViews>(views_.data(), views_.size()), truth));
        }

        return Status();
    }

    Status FreeHostAssignment::write_leaf(std::size_t leaf,
                                          SushiRuntime::span<float> values) const noexcept
    {
        SA_FAIL_IF(leaf >= leaves_.size()
                       || static_cast<std::int64_t>(values.size()) != leaves_[leaf].elements,
                   StatusCode::InvalidDescription,
                   "the anchor-free assignment has no leaf {} of {} values", leaf, values.size());

        const LeafSource& source = sources_[leaf];
        switch (source.source)
        {
            case Source::Stage:
                return stages_[source.copy].write_leaf(source.index, values);
            case Source::Projection:
                Detect::Free::fill_distribution_projection(values);
                break;
            case Source::OneToManyWeight:
                values[0] = one_to_many_weight_;
                break;
            case Source::OneToOneWeight:
                values[0] = 1.0f - one_to_many_weight_;
                break;
        }

        return Status();
    }

    const FreeObjective& FreeHostAssignment::objective() const noexcept
    {
        return objective_;
    }

    const FreeAssignmentStage& FreeHostAssignment::stage() const noexcept
    {
        return stages_.front();
    }

    void FreeHostAssignment::set_one_to_many_weight(float weight) noexcept
    {
        one_to_many_weight_ = weight;
    }

    float FreeHostAssignment::one_to_many_weight() const noexcept
    {
        return one_to_many_weight_;
    }

} // namespace SushiAI::Vision::Training
