/**************************************************************************/
/* free_objective.cpp                                                     */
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
 * @file free_objective.cpp
 * @brief Implements FreeObjective over the assignment stage's leaves and the loss graph.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/free_objective.hpp>

#include <cstddef>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>

#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/vision/training/free_detection_loss.hpp>

namespace SushiAI::Vision::Training
{
    namespace
    {
        /**
         * @brief Returns the id of output @p name.
         * @pre @p outputs are the outputs the objective's facts were derived from.
         */
        [[nodiscard]] Graph::ValueID port_of(const NN::ModelOutputs& outputs,
                                             const std::string& name)
        {
            const Result<Graph::ValueID> found = outputs.at(name);
            SA_FATAL_IF(!found.has_value(), "{}", found.status().message());
            return found.value();
        }

        /** @brief Names the part a loss term of the one-to-one copy adds to its name in a trace. */
        constexpr std::string_view K_ONE_TO_ONE_SUFFIX = ".one_to_one";

        /** @brief Pairs the name a term is kept and published under with its id in a copy. */
        using TermColumn = std::pair<std::string_view, Graph::ValueID FreeLossTermIDs::*>;

        /** @brief Lists the terms of a copy that the trace keeps and the metrics publish. */
        constexpr TermColumn K_TERMS[] = {
            {K_FREE_BOX_VALUE, &FreeLossTermIDs::box},
            {K_FREE_CLASSES_VALUE, &FreeLossTermIDs::classes},
            {K_FREE_DISTRIBUTION_VALUE, &FreeLossTermIDs::distribution},
            {K_FREE_L1_VALUE, &FreeLossTermIDs::l1},
        };

        /** @brief Returns the name under which a trace keeps a term of the one-to-one copy. */
        [[nodiscard]] std::string one_to_one_name(std::string_view name)
        {
            return std::string(name) + std::string(K_ONE_TO_ONE_SUFFIX);
        }

        /** @brief Keeps every term @p ids holds in @p trace, named for one copy or the other. */
        void keep_terms(const FreeLossTermIDs& ids, FreeBranch branch, Train::LossTrace& trace)
        {
            for (const auto& [name, member] : K_TERMS)
            {
                if (ids.*member == Graph::K_NO_VALUE)
                    continue;

                trace.add(branch == FreeBranch::OneToOne ? one_to_one_name(name)
                                                         : std::string(name),
                          ids.*member);
            }
        }

        /** @brief Returns the field of @p level a leaf of @p kind fills, or null for none. */
        [[nodiscard]] Graph::ValueID* level_field(FreeLevelLossValues& level,
                                                  FreeLeafKind kind) noexcept
        {
            switch (kind)
            {
                case FreeLeafKind::TargetScores:
                    return &level.target_scores;
                case FreeLeafKind::BoxMask:
                    return &level.box_mask;
                case FreeLeafKind::NormalizedWeight:
                    return &level.normalized_weight;
                case FreeLeafKind::TargetBoxes:
                    return &level.target_boxes;
                case FreeLeafKind::TargetDistances:
                    return &level.target_distances;
                case FreeLeafKind::L1Scale:
                    return &level.l1_scale;
                case FreeLeafKind::SafeBoxes:
                    return &level.safe_boxes;
                case FreeLeafKind::DistributionWeights:
                    return &level.distribution_weights;
                case FreeLeafKind::AnchorPoints:
                    return &level.anchor_points;
                case FreeLeafKind::ScoreWeights:
                    return &level.score_weights;
                case FreeLeafKind::AnchorStrides:
                case FreeLeafKind::TargetScoresSum:
                    break;
            }
            return nullptr;
        }
    } // namespace

    Result<FreeObjective> FreeObjective::make(FreeModelFacts facts, Detect::Free::FreeTask task,
                                              std::int64_t batch, FreeLossGains gains,
                                              std::shared_ptr<const FreeClassLoss> class_loss,
                                              FreeBranchWeights weights,
                                              bool reads_sample_weight) noexcept
    {
        SA_FAIL_IF(class_loss == nullptr, StatusCode::InvalidDescription,
                   "an anchor-free objective needs a class loss");
        SA_TRY(validate_free_loss_gains(gains));
        SA_TRY(validate_free_branch_weights(weights));
        SA_TRY_ASSIGN(const FreeAssignmentStage stage,
                      FreeAssignmentStage::make(facts, task, batch, FreeBranch::OneToMany,
                                                reads_sample_weight));

        std::vector<FreeLeaf> leaves = stage.leaves();
        if (facts.has_one_to_one)
        {
            SA_TRY_ASSIGN(const FreeAssignmentStage one_to_one,
                          FreeAssignmentStage::make(facts, task, batch, FreeBranch::OneToOne,
                                                    reads_sample_weight));
            leaves.insert(leaves.end(), one_to_one.leaves().begin(), one_to_one.leaves().end());
        }
        return Result<FreeObjective>(FreeObjective(std::move(facts), std::move(task), batch,
                                                   gains, std::move(class_loss), weights,
                                                   std::move(leaves), reads_sample_weight));
    }

    FreeObjective::FreeObjective(FreeModelFacts facts, Detect::Free::FreeTask task,
                                 std::int64_t batch, FreeLossGains gains,
                                 std::shared_ptr<const FreeClassLoss> class_loss,
                                 FreeBranchWeights weights,
                                 std::vector<FreeLeaf> stage_leaves,
                                 bool reads_sample_weight) noexcept
        : facts_(std::move(facts)),
          task_(std::move(task)),
          batch_(batch),
          gains_(gains),
          class_loss_(std::move(class_loss)),
          weights_(weights),
          stage_leaves_(std::move(stage_leaves)),
          reads_sample_weight_(reads_sample_weight)
    {

    }

    void FreeObjective::declare(const Graph::GraphBuilder& builder,
                                Train::ObjectiveLeaves& leaves) const
    {
        for (const FreeLeaf& leaf : stage_leaves_)
        {
            if (reads_leaf(leaf.kind))
                leaves.add(leaf.role, builder.input(leaf.shape, leaf.role, DType::Float32));
        }
        if (reads_sample_weight_)
        {
            leaves.require(Data::TargetDescription{
                std::string(Data::K_ROLE_SAMPLE_WEIGHT), Shape{}, DType::Float32, 0});
            leaves.accept(Data::K_ROLE_SAMPLE_WEIGHT);
        }

        if (facts_.reg_max > 1)
        {
            leaves.add(K_FREE_PROJECTION_ROLE,
                       builder.input(Shape{facts_.reg_max, 1}, std::string(K_FREE_PROJECTION_ROLE),
                                     DType::Float32));
        }

        if (facts_.has_one_to_one)
        {
            for (const std::string_view role :
                 {K_FREE_ONE_TO_MANY_WEIGHT_ROLE, K_FREE_ONE_TO_ONE_WEIGHT_ROLE})
                leaves.add(role, builder.input(Shape{1}, std::string(role), DType::Float32));
        }
    }

    Result<Train::LossTrace> FreeObjective::loss(
        const Graph::GraphBuilder& builder, const Graph::Graph& graph,
        const NN::ModelOutputs& outputs, const Train::ObjectiveLeaves& leaves) const
    {
        SA_TRY_ASSIGN(const FreeLossTermIDs one_to_many,
                      branch_loss(builder, graph, outputs, leaves, FreeBranch::OneToMany));

        if (!facts_.has_one_to_one)
        {
            Train::LossTrace trace(one_to_many.total);
            keep_terms(one_to_many, FreeBranch::OneToMany, trace);

            return trace;
        }

        SA_TRY_ASSIGN(const FreeLossTermIDs one_to_one,
                      branch_loss(builder, graph, outputs, leaves, FreeBranch::OneToOne));
        const Graph::ValueID one_to_many_weight = leaves.at(K_FREE_ONE_TO_MANY_WEIGHT_ROLE);
        const Graph::ValueID one_to_one_weight = leaves.at(K_FREE_ONE_TO_ONE_WEIGHT_ROLE);

        SA_TRY_ASSIGN(const Graph::ValueID total,
                      builder.add(builder.mul(one_to_many.total, one_to_many_weight),
                                  builder.mul(one_to_one.total, one_to_one_weight)));

        Train::LossTrace trace(total);
        keep_terms(one_to_many, FreeBranch::OneToMany, trace);
        keep_terms(one_to_one, FreeBranch::OneToOne, trace);
        trace.add(K_FREE_ONE_TO_MANY_WEIGHT_ROLE, one_to_many_weight);
        trace.add(K_FREE_ONE_TO_ONE_WEIGHT_ROLE, one_to_one_weight);

        return trace;
    }

    Result<FreeLossTermIDs> FreeObjective::branch_loss(const Graph::GraphBuilder& builder,
                                                       const Graph::Graph& graph,
                                                       const NN::ModelOutputs& outputs,
                                                       const Train::ObjectiveLeaves& leaves,
                                                       FreeBranch branch) const
    {
        FreeLossValues values;
        values.levels.resize(facts_.levels.size());
        for (std::size_t level = 0; level < facts_.levels.size(); ++level)
        {
            const FreeLevelPorts& ports = branch == FreeBranch::OneToOne
                                        ? facts_.levels[level].one_to_one
                                        : facts_.levels[level].one_to_many;
            values.levels[level].boxes = port_of(outputs, ports.boxes);
            values.levels[level].scores = port_of(outputs, ports.scores);
        }

        for (const FreeLeaf& leaf : stage_leaves_)
        {
            if (leaf.branch != branch || !reads_leaf(leaf.kind))
                continue;

            if (leaf.kind == FreeLeafKind::TargetScoresSum)
            {
                values.target_scores_sum = leaves.at(leaf.role);
                continue;
            }
            Graph::ValueID* const field =
                level_field(values.levels[static_cast<std::size_t>(leaf.level)], leaf.kind);
            SA_FATAL_IF(field == nullptr, "the leaf '{}' has no place in the loss", leaf.role);
            *field = leaves.at(leaf.role);
        }

        if (facts_.reg_max > 1)
            values.projection = leaves.at(K_FREE_PROJECTION_ROLE);

        return emit_free_detection_loss(builder, graph, facts_, values, gains_, *class_loss_);
    }

    Result<NN::ModelOutputs> FreeObjective::declare_metric_values(
        const Graph::GraphBuilder& builder, const NN::ModelOutputs&,
        const Train::LossTrace& trace) const
    {
        NN::ModelOutputs values;

        for (const auto& [name, member] : K_TERMS)
        {
            // An evaluation graph passes the empty trace, which keeps no term.
            if (!trace.has(name))
                continue;

            Graph::ValueID published = trace.at(name);
            const std::string one_to_one = one_to_one_name(name);
            if (trace.has(one_to_one))
            {
                SA_TRY_ASSIGN(published,
                              builder.add(builder.mul(published,
                                                      trace.at(K_FREE_ONE_TO_MANY_WEIGHT_ROLE)),
                                          builder.mul(trace.at(one_to_one),
                                                      trace.at(K_FREE_ONE_TO_ONE_WEIGHT_ROLE))));
            }

            SA_TRY(::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                            [&values, name = name, published]() -> Status
            {
                return values.add(std::string(name), published);
            }));
        }

        return Result<NN::ModelOutputs>(std::move(values));
    }

    std::string_view FreeObjective::name() const noexcept
    {
        return K_FREE_OBJECTIVE_TYPE;
    }

    bool FreeObjective::reads_leaf(FreeLeafKind kind) const noexcept
    {
        switch (kind)
        {
            case FreeLeafKind::AnchorStrides:
                return false;
            case FreeLeafKind::TargetDistances:
            case FreeLeafKind::L1Scale:
                return gains_.l1_gain > 0.0f;
            default:
                return true;
        }
    }

    const std::vector<FreeLeaf>& FreeObjective::stage_leaves() const noexcept
    {
        return stage_leaves_;
    }

    const FreeModelFacts& FreeObjective::facts() const noexcept
    {
        return facts_;
    }

    const Detect::Free::FreeTask& FreeObjective::task() const noexcept
    {
        return task_;
    }

    std::int64_t FreeObjective::batch() const noexcept
    {
        return batch_;
    }

    const FreeLossGains& FreeObjective::gains() const noexcept
    {
        return gains_;
    }

    bool FreeObjective::reads_sample_weight() const noexcept
    {
        return reads_sample_weight_;
    }

    const FreeBranchWeights& FreeObjective::branch_weights() const noexcept
    {
        return weights_;
    }

    FreeLossTerms free_loss_terms(const StepLosses& losses) noexcept
    {
        FreeLossTerms terms;
        terms.total = losses.total;
        terms.box = losses.value_of(K_FREE_BOX_VALUE);
        terms.classes = losses.value_of(K_FREE_CLASSES_VALUE);
        terms.distribution = losses.value_of(K_FREE_DISTRIBUTION_VALUE);
        terms.l1 = losses.value_of(K_FREE_L1_VALUE);
        return terms;
    }

    Status add_free_loss_metrics(const FreeLossTerms& terms, Train::Metrics& metrics) noexcept
    {
        SA_TRY(metrics.add(Train::Metric{"box", terms.box, false}));
        SA_TRY(metrics.add(Train::Metric{"class", terms.classes, false}));
        SA_TRY(metrics.add(Train::Metric{"distribution", terms.distribution, false}));
        return metrics.add(Train::Metric{"l1", terms.l1, false});
    }

} // namespace SushiAI::Vision::Training
