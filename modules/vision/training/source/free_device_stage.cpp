/**************************************************************************/
/* free_device_stage.cpp                                                  */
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
 * @file free_device_stage.cpp
 * @brief Implements FreeDeviceStage.
 * @author Mustafa Garip
 */

#include "free_device_stage.hpp"

#include <algorithm>
#include <limits>
#include <utility>

#include <SushiBLAS/reductions/reductions.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/vision/detect/box_format.hpp>
#include <SushiAI/vision/detect/free/anchors.hpp>
#include <SushiAI/vision/detect/free/distribution_targets.hpp>
#include <SushiAI/vision/detect/free/target_leaves.hpp>

#include "free_assigner_config.hpp"

namespace SushiAI::Vision::Training
{
    namespace
    {
        /** @brief Holds the most anchors one work-item ranks for a box. */
        constexpr std::size_t K_SLICE_ANCHORS = 128;

        /** @brief Holds what a level's first_bad reads when every value is finite. */
        constexpr std::int32_t K_ALL_FINITE = std::numeric_limits<std::int32_t>::max();

        /**
         * @brief Returns the tensor @p tensors holds as @p name; stops the process for none.
         * @tparam Named NamedPorts or NamedLeaves.
         */
        template<typename Named>
        typename Named::mapped_type find(const Named& tensors, const std::string& name)
        {
            const auto found = tensors.find(name);
            SA_FATAL_IF(found == tensors.end(), "the assignment was given no tensor for '{}'",
                        name);
            return found->second;
        }

        /** @brief Returns the lists @p anchors anchors are ranked in. */
        std::size_t lists_of(std::size_t anchors) noexcept
        {
            return (anchors + K_SLICE_ANCHORS - 1) / K_SLICE_ANCHORS;
        }

        /** @brief Allocates a tensor of @p rows by @p columns elements. */
        Result<SushiBLAS::Tensor> make_rows(SushiBLAS::Engine& engine, std::size_t rows,
                                            std::size_t columns, DType dtype = DType::Float32)
        {
            return allocate_tensor(engine,
                                   Shape{static_cast<std::int64_t>(rows),
                                         static_cast<std::int64_t>(columns)},
                                   dtype);
        }

        /** @brief Returns InvalidDescription naming value @p at of the @p part port of a level. */
        Status refuse_value(const SushiBLAS::Tensor& port, std::size_t level, const char* part,
                            std::int32_t at)
        {
            float value = 0.0f;
            SA_TRY(read_elements(port, at, SushiRuntime::span<float>(&value, 1)));
            SA_FAIL_IF(true, StatusCode::InvalidDescription,
                       "level {} {} {} is {}; every output must be finite", level, part, at,
                       value);
            return Status();
        }
    } // namespace

    Result<std::unique_ptr<FreeDeviceStage>> FreeDeviceStage::make(
        SushiBLAS::Engine& engine, const FreeObjective& objective, FreeBranch branch,
        const NamedPorts& ports, const NamedLeaves& leaves)
    {
        std::unique_ptr<FreeDeviceStage> stage(new FreeDeviceStage(objective, branch));
        stage->find_tensors(objective, branch, ports, leaves);
        SA_TRY(stage->prepare(engine, objective));
        return stage;
    }

    FreeDeviceStage::FreeDeviceStage(const FreeObjective& objective, FreeBranch branch)
    {
        const FreeModelFacts& facts = objective.facts();
        const Detect::Free::AssignerConfig config =
            free_assigner_config(facts, objective.task(), branch);
        rule_ = DeviceKernels::AssignmentRule{config.alpha, config.beta, config.stride_val,
                                              config.eps};
        kept_ = {static_cast<std::size_t>(config.topk), static_cast<std::size_t>(config.topk2)};

        extents_.images = static_cast<std::size_t>(objective.batch());
        extents_.classes = static_cast<std::size_t>(facts.classes);
        extents_.bins = static_cast<std::size_t>(facts.reg_max);

        const FreeLevelFacts& finest = facts.levels.front();
        image_size_ = {static_cast<float>(finest.width * finest.stride),
                       static_cast<float>(finest.height * finest.stride)};
    }

    void FreeDeviceStage::find_tensors(const FreeObjective& objective, FreeBranch branch,
                                       const NamedPorts& ports, const NamedLeaves& leaves)
    {
        for (const FreeLevelFacts& facts : objective.facts().levels)
        {
            const FreeLevelPorts& names =
                branch == FreeBranch::OneToOne ? facts.one_to_one : facts.one_to_many;
            const auto cells = static_cast<std::size_t>(facts.height * facts.width);

            Level level;
            level.place = DeviceKernels::AssignmentLevel{extents_.anchors, cells};
            level.boxes = find(ports, names.boxes);
            level.scores = find(ports, names.scores);
            level.first_list = lists_;
            levels_.push_back(std::move(level));

            extents_.anchors += cells;
            lists_ += lists_of(cells);
        }

        for (const FreeLeaf& leaf : objective.stage_leaves())
        {
            if (leaf.branch != branch || !objective.reads_leaf(leaf.kind))
                continue;

            SushiBLAS::Tensor* const tensor = find(leaves, leaf.role);
            if (leaf.kind == FreeLeafKind::TargetScoresSum)
                divisor_ = tensor;
            else
                levels_[static_cast<std::size_t>(leaf.level)].leaves[leaf.kind] = tensor;
        }
        SA_FATAL_IF(divisor_ == nullptr, "an anchor-free loss reads the sum of its targets");
    }

    Status FreeDeviceStage::prepare(SushiBLAS::Engine& engine, const FreeObjective& objective)
    {
        std::vector<Detect::Free::FeatureLevel> grid;
        for (const FreeLevelFacts& level : objective.facts().levels)
            grid.push_back(Detect::Free::FeatureLevel{level.height, level.width,
                                                      static_cast<float>(level.stride)});
        std::vector<float> points(extents_.anchors * Detect::Free::K_POINT_VALUES);
        std::vector<float> strides(extents_.anchors);
        SA_TRY(Detect::Free::make_anchors(grid, points, strides));

        std::vector<float> anchors;
        anchors.reserve(extents_.anchors * DeviceKernels::K_ANCHOR_VALUES);
        for (std::size_t anchor = 0; anchor < extents_.anchors; ++anchor)
        {
            anchors.push_back(points[anchor * Detect::Free::K_POINT_VALUES]);
            anchors.push_back(points[anchor * Detect::Free::K_POINT_VALUES + 1]);
            anchors.push_back(strides[anchor]);
        }
        SA_TRY_ASSIGN(anchors_,
                      make_rows(engine, extents_.anchors, DeviceKernels::K_ANCHOR_VALUES));
        SA_TRY(write_elements(anchors_, anchors));

        const std::size_t rows = extents_.images * extents_.anchors;
        SA_TRY_ASSIGN(predicted_, make_rows(engine, rows, Detect::K_BOX_VALUES));
        SA_TRY_ASSIGN(owners_, make_rows(engine, rows, 1, DType::Int32));
        SA_TRY_ASSIGN(holders_, make_rows(engine, rows, 1, DType::Int32));
        SA_TRY_ASSIGN(metrics_, make_rows(engine, rows, 1));
        SA_TRY_ASSIGN(scores_, make_rows(engine, rows, 1));
        SA_TRY_ASSIGN(total_, make_rows(engine, 1, 1));
        for (Level& level : levels_)
        {
            const std::int64_t values =
                std::max(level.boxes->num_elements, level.scores->num_elements);
            SA_FAIL_IF(values >= K_ALL_FINITE, StatusCode::InvalidDescription,
                       "a port of {} values is larger than the {} the assignment counts", values,
                       K_ALL_FINITE - 1);
            SA_TRY_ASSIGN(level.first_bad, make_rows(engine, 2, 1, DType::Int32));
            SA_TRY(write_elements(level.first_bad,
                                  std::vector<std::int32_t>(2, K_ALL_FINITE)));
        }

        return write_constant_leaves(points);
    }

    Status FreeDeviceStage::write_constant_leaves(const std::vector<float>& points)
    {
        for (const Level& level : levels_)
        {
            const std::size_t cells = level.place.anchors;
            if (SushiBLAS::Tensor* const leaf = leaf_of(level, FreeLeafKind::AnchorPoints))
            {
                const std::size_t width = cells * Detect::Free::K_POINT_VALUES;
                const float* const from =
                    points.data() + level.place.first * Detect::Free::K_POINT_VALUES;
                std::vector<float> values(extents_.images * width);
                for (std::size_t at = 0; at < values.size(); ++at)
                    values[at] = from[at % width];
                SA_TRY(write_elements(*leaf, values));
            }
            if (SushiBLAS::Tensor* const leaf = leaf_of(level, FreeLeafKind::SafeBoxes))
            {
                std::vector<float> values(extents_.images * cells * Detect::K_BOX_VALUES);
                for (std::size_t at = 0; at < values.size(); ++at)
                    values[at] = Detect::Free::K_SAFE_BOX[at % Detect::K_BOX_VALUES];
                SA_TRY(write_elements(*leaf, values));
            }
        }
        return Status();
    }

    Status FreeDeviceStage::resize(SushiBLAS::Engine& engine, std::size_t slots)
    {
        extents_.boxes = slots;
        const std::size_t boxes = extents_.images * slots;
        const std::size_t kept = std::max(kept_[0], kept_[1]);
        SA_TRY_ASSIGN(list_metrics_, make_rows(engine, boxes, lists_ * kept));
        SA_TRY_ASSIGN(list_anchors_, make_rows(engine, boxes, lists_ * kept, DType::Int32));
        SA_TRY_ASSIGN(pick_metrics_, make_rows(engine, boxes, kept));
        SA_TRY_ASSIGN(pick_anchors_, make_rows(engine, boxes, kept, DType::Int32));
        SA_TRY_ASSIGN(largest_,
                      make_rows(engine, boxes, DeviceKernels::K_LARGEST_VALUES, DType::Int32));
        return Status();
    }

    void FreeDeviceStage::record(SushiBLAS::TaskRecorder& recorder, const DeviceTruth& truth)
    {
        const DeviceKernels::AssignmentState state{
            anchors_,      truth.boxes(), truth.labels(), predicted_, owners_, holders_,
            list_metrics_, list_anchors_, pick_metrics_,  pick_anchors_, metrics_, largest_,
            scores_};

        for (Level& level : levels_)
            DeviceKernels::record_prediction_decode(recorder, extents_, level.place, *level.boxes,
                                                    *level.scores, state, level.first_bad);

        record_ranking(recorder, kept_[0], false, state);
        if (kept_[1] != kept_[0])
            record_ranking(recorder, kept_[1], true, state);

        for (const Level& level : levels_)
            DeviceKernels::record_owner_metrics(recorder, extents_, level.place, rule_,
                                                *level.scores, state);
        DeviceKernels::record_target_scores(recorder, extents_, rule_, state);
        SushiBLAS::ReductionOps(recorder).sum(scores_, total_);
        DeviceKernels::record_score_divisor(recorder, total_,
                                            Detect::Free::K_MIN_TARGET_SCORES_SUM, *divisor_);

        for (Level& level : levels_)
            record_leaves(recorder, level, truth, state);
    }

    void FreeDeviceStage::record_ranking(SushiBLAS::TaskRecorder& recorder, std::size_t kept,
                                         bool settled, const DeviceKernels::AssignmentState& state)
    {
        const DeviceKernels::CandidateLists cut{kept, K_SLICE_ANCHORS, lists_};
        for (const Level& level : levels_)
            DeviceKernels::record_candidate_lists(recorder, extents_, level.place, rule_, cut,
                                                  level.first_list, settled, *level.scores, state);
        DeviceKernels::record_candidate_picks(recorder, extents_, cut, state);
        DeviceKernels::record_contest_settling(recorder, extents_, rule_, state);
    }

    void FreeDeviceStage::record_leaves(SushiBLAS::TaskRecorder& recorder, Level& level,
                                        const DeviceTruth& truth,
                                        const DeviceKernels::AssignmentState& state)
    {
        SushiBLAS::Tensor& weight = *leaf_of(level, FreeLeafKind::NormalizedWeight);
        DeviceKernels::record_class_leaf(recorder, extents_, level.place, state,
                                         *leaf_of(level, FreeLeafKind::TargetScores));
        DeviceKernels::record_box_leaves(recorder, extents_, level.place,
                                         Detect::Free::K_SAFE_BOX, state, *divisor_,
                                         truth.weights(), *leaf_of(level, FreeLeafKind::BoxMask),
                                         weight, *leaf_of(level, FreeLeafKind::TargetBoxes));

        if (SushiBLAS::Tensor* const leaf = leaf_of(level, FreeLeafKind::ScoreWeights))
            DeviceKernels::record_image_weight_leaf(recorder, extents_, level.place,
                                                    truth.weights(), *leaf);
        if (SushiBLAS::Tensor* const leaf = leaf_of(level, FreeLeafKind::DistributionWeights))
            DeviceKernels::record_distribution_leaf(recorder, extents_, level.place,
                                                    Detect::Free::K_DISTRIBUTION_MARGIN, state,
                                                    weight, *leaf);
        if (SushiBLAS::Tensor* const leaf = leaf_of(level, FreeLeafKind::TargetDistances))
            DeviceKernels::record_distance_leaves(recorder, extents_, level.place, image_size_,
                                                  state, weight, *leaf,
                                                  *leaf_of(level, FreeLeafKind::L1Scale));
    }

    Status FreeDeviceStage::check_ports()
    {
        for (std::size_t level = 0; level < levels_.size(); ++level)
        {
            Level& held = levels_[level];
            std::array<std::int32_t, 2> first{};
            SA_TRY(read_elements(held.first_bad, 0,
                                 SushiRuntime::span<std::int32_t>(first.data(), first.size())));
            if (first[0] == K_ALL_FINITE && first[1] == K_ALL_FINITE)
                continue;

            SA_TRY(write_elements(held.first_bad,
                                  std::vector<std::int32_t>(first.size(), K_ALL_FINITE)));
            return first[0] != K_ALL_FINITE
                     ? refuse_value(*held.boxes, level, "box output", first[0])
                     : refuse_value(*held.scores, level, "score", first[1]);
        }
        return Status();
    }

    SushiBLAS::Tensor* FreeDeviceStage::leaf_of(const Level& level, FreeLeafKind kind)
    {
        const auto found = level.leaves.find(kind);
        return found == level.leaves.end() ? nullptr : found->second;
    }

} // namespace SushiAI::Vision::Training
