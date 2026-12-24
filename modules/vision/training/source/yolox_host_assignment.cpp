/**************************************************************************/
/* yolox_host_assignment.cpp                                              */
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
 * @file yolox_host_assignment.cpp
 * @brief Implements the host assignment of a YOLOX training step.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/yolox_host_assignment.hpp>

#include <algorithm>
#include <utility>

#include <SushiAI/profile/profile.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/detect/box_format.hpp>
#include <SushiAI/vision/detect/float_order.hpp>
#include <SushiAI/vision/detect/level_rows.hpp>
#include <SushiAI/vision/training/detection_truth_check.hpp>

namespace SushiAI::Vision::Training
{
    namespace
    {
        /** @brief Holds the ports of one level: classes, boxes, objectness. */
        constexpr std::size_t K_PORTS_PER_LEVEL = 3;

        /** @brief Returns the array of @p targets a leaf of @p kind reads. */
        [[nodiscard]] const std::vector<float>& array_of(
            const Detect::Yolox::YoloxTargetLeaves& targets, YoloxLeafKind kind) noexcept
        {
            switch (kind)
            {
                case YoloxLeafKind::Grid:
                    break;
                case YoloxLeafKind::BoxMask:
                    return targets.box_mask;
                case YoloxLeafKind::BoxTargets:
                    return targets.box_targets;
                case YoloxLeafKind::BoxWeights:
                    return targets.box_weights;
                case YoloxLeafKind::ObjectnessTargets:
                    return targets.objectness_targets;
                case YoloxLeafKind::ObjectnessWeights:
                    return targets.objectness_weights;
                case YoloxLeafKind::ClassTargets:
                    return targets.class_targets;
                case YoloxLeafKind::ClassWeights:
                    return targets.class_weights;
                case YoloxLeafKind::L1Targets:
                    return targets.l1_targets;
                case YoloxLeafKind::L1Weights:
                    return targets.l1_weights;
            }
            return targets.grid;
        }
    } // namespace

    Result<std::unique_ptr<YoloxHostAssignment>> YoloxHostAssignment::make(
        const YoloxObjective& objective) noexcept
    {
        SA_TRY_ASSIGN(Detect::Yolox::SimOTAAssigner assigner,
                      Detect::Yolox::SimOTAAssigner::make(objective.task().assignment));

        return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<YoloxHostAssignment>(
                new YoloxHostAssignment(objective, std::move(assigner)));
        });
    }

    YoloxHostAssignment::YoloxHostAssignment(const YoloxObjective& objective,
                                             Detect::Yolox::SimOTAAssigner assigner)
        : objective_(objective),
          assigner_(std::move(assigner))
    {
        const std::vector<Detect::Yolox::YoloxGrid>& levels = objective_.facts().levels;
        anchors_ = Detect::Yolox::build_yolox_anchors(
            SushiRuntime::span<const Detect::Yolox::YoloxGrid>(levels.data(), levels.size()));
        views_.resize(levels.size());
        for (std::size_t level = 0; level < levels.size(); ++level)
        {
            views_[level].height = levels[level].height;
            views_[level].width = levels[level].width;
            views_[level].stride = static_cast<float>(levels[level].stride);
        }

        list_ports();
        list_leaves();
    }

    void YoloxHostAssignment::list_ports()
    {
        const YoloxModelFacts& facts = objective_.facts();
        for (std::size_t level = 0; level < facts.levels.size(); ++level)
        {
            const std::int64_t cells = objective_.batch() * facts.levels[level].height
                                     * facts.levels[level].width;
            const YoloxLevelPorts& names = facts.ports[level];
            ports_.push_back(HostValue{names.classes, cells * facts.classes});
            ports_.push_back(HostValue{
                names.boxes, cells * static_cast<std::int64_t>(Detect::K_BOX_VALUES)});
            ports_.push_back(HostValue{names.objectness, cells});
        }
    }

    void YoloxHostAssignment::list_leaves()
    {
        for (const YoloxLeaf& leaf : objective_.leaves())
        {
            leaves_.push_back(HostValue{leaf.role, leaf.shape.num_elements()});
            sources_.push_back(
                LeafSource{Source::Targets, leaf.kind, leaf.level, leaf.shape.dim(3)});
        }

        leaves_.push_back(HostValue{std::string(K_YOLOX_FOREGROUND_ROLE), 1});
        sources_.push_back(LeafSource{Source::ForegroundCount, YoloxLeafKind::Grid, 0, 1});
        if (objective_.settings().l1_epochs > 0)
        {
            leaves_.push_back(HostValue{std::string(K_YOLOX_L1_SWITCH_ROLE), 1});
            sources_.push_back(LeafSource{Source::L1Switch, YoloxLeafKind::Grid, 0, 1});
        }
    }

    const std::vector<HostValue>& YoloxHostAssignment::ports() const noexcept
    {
        return ports_;
    }

    const std::vector<HostValue>& YoloxHostAssignment::leaves() const noexcept
    {
        return leaves_;
    }

    Status YoloxHostAssignment::check(const Detect::GroundTruthBatch& truth) const noexcept
    {
        SA_TRY(check_truth_layout(truth, objective_.batch(), "ports were traced for"));
        SA_TRY(check_truth_weights(truth, objective_.reads_sample_weight()));
        SA_TRY(check_truth_finite(truth));

        return check_truth_labels(truth, objective_.facts().classes, "the model");
    }

    Status YoloxHostAssignment::decode(
        SushiRuntime::span<const SushiRuntime::span<const float>> ports)
    {
        SA_FAIL_IF(ports.size() != ports_.size(), StatusCode::InvalidDescription,
                   "the YOLOX assignment reads {} ports; got {}", ports_.size(), ports.size());
        for (std::size_t port = 0; port < ports.size(); ++port)
        {
            SA_FAIL_IF(static_cast<std::int64_t>(ports[port].size()) != ports_[port].elements,
                       StatusCode::InvalidDescription, "the port '{}' holds {} values; it "
                       "needs {}", ports_[port].name, ports[port].size(), ports_[port].elements);
            const std::int64_t bad = Detect::first_non_finite(ports[port]);
            SA_FAIL_IF(bad >= 0, StatusCode::InvalidDescription,
                       "the port '{}' holds {} at {}; every output must be finite",
                       ports_[port].name, ports[port][static_cast<std::size_t>(bad)], bad);
        }

        for (std::size_t level = 0; level < views_.size(); ++level)
        {
            views_[level].classes = ports[level * K_PORTS_PER_LEVEL];
            views_[level].boxes = ports[level * K_PORTS_PER_LEVEL + 1];
            views_[level].objectness = ports[level * K_PORTS_PER_LEVEL + 2];
        }
        SA_TRY(Detect::Yolox::decode_yolox(
            SushiRuntime::span<const Detect::Yolox::YoloxLevel>(views_.data(), views_.size()),
            objective_.batch(), objective_.facts().classes, decoded_));

        const SushiRuntime::span<const float> boxes(decoded_.boxes.data(), decoded_.boxes.size());
        const std::int64_t bad = Detect::first_non_finite(boxes);
        SA_FAIL_IF(bad >= 0, StatusCode::InvalidDescription,
                   "decoded box value {} is {}; a log size the head predicts overflows", bad,
                   boxes[static_cast<std::size_t>(bad)]);
        return Status();
    }

    Status YoloxHostAssignment::assign(
        SushiRuntime::span<const SushiRuntime::span<const float>> ports,
        const Detect::GroundTruthBatch& truth) noexcept
    {
        return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Execute,
                                        [this, ports, &truth]() -> Status
        {
            SA_ZONE("host", "assign");
            SA_TRY(decode(ports));

            Detect::Yolox::SimOTAInputs inputs;
            inputs.batch = objective_.batch();
            inputs.anchors = objective_.facts().cells();
            inputs.classes = objective_.facts().classes;
            inputs.max_boxes = truth.max_boxes;
            inputs.scores = {decoded_.scores.data(), decoded_.scores.size()};
            inputs.boxes = {decoded_.boxes.data(), decoded_.boxes.size()};
            inputs.centres = {anchors_.centres.data(), anchors_.centres.size()};
            inputs.strides = {anchors_.strides.data(), anchors_.strides.size()};
            inputs.gt_labels = {truth.labels.data(), truth.labels.size()};
            inputs.gt_boxes = {truth.boxes.data(), truth.boxes.size()};
            inputs.gt_valid = {truth.valid.data(), truth.valid.size()};
            SA_TRY(assigner_.assign(inputs, assignment_));

            return Detect::Yolox::build_yolox_target_leaves(
                assignment_, anchors_, {truth.weights.data(), truth.weights.size()}, targets_);
        });
    }

    Status YoloxHostAssignment::write_leaf(std::size_t leaf,
                                           SushiRuntime::span<float> values) const noexcept
    {
        SA_FAIL_IF(leaf >= leaves_.size()
                       || static_cast<std::int64_t>(values.size()) != leaves_[leaf].elements,
                   StatusCode::InvalidDescription,
                   "the YOLOX assignment has no leaf {} of {} values", leaf, values.size());

        const LeafSource& source = sources_[leaf];
        if (source.source == Source::ForegroundCount)
        {
            values[0] = targets_.foreground_count;
            return Status();
        }
        if (source.source == Source::L1Switch)
        {
            values[0] = l1_ ? 1.0f : 0.0f;
            return Status();
        }

        std::int64_t offset = 0;
        for (std::size_t level = 0; level < source.level; ++level)
            offset += objective_.facts().levels[level].height
                    * objective_.facts().levels[level].width;
        const Detect::Yolox::YoloxGrid& grid = objective_.facts().levels[source.level];
        const Detect::LevelPlacement placement{objective_.batch(), objective_.facts().cells(),
                                               source.channels, offset, grid.height * grid.width};
        const std::vector<float>& joined = array_of(targets_, source.kind);

        return Detect::split_level({joined.data(), joined.size()}, placement, values);
    }

    const YoloxObjective& YoloxHostAssignment::objective() const noexcept
    {
        return objective_;
    }

    const Detect::Assignment& YoloxHostAssignment::assignment() const noexcept
    {
        return assignment_;
    }

    void YoloxHostAssignment::set_l1(bool enabled) noexcept
    {
        l1_ = enabled;
    }

    bool YoloxHostAssignment::l1() const noexcept
    {
        return l1_;
    }

} // namespace SushiAI::Vision::Training
