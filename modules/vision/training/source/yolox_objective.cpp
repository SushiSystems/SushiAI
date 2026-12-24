/**************************************************************************/
/* yolox_objective.cpp                                                    */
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
 * @file yolox_objective.cpp
 * @brief Implements the training objective of a YOLOX detector.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/yolox_objective.hpp>

#include <utility>

#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/training/yolox_detection_loss.hpp>

namespace SushiAI::Vision::Training
{
    namespace
    {
        /** @brief Says how one kind of leaf is named, shaped and read by the loss. */
        struct LeafColumn
        {
            YoloxLeafKind kind;                      /**< The kind. */
            std::string_view name;                   /**< The name in its role. */
            std::int64_t channels;                   /**< Values per cell; 0 means C. */
            Graph::ValueID YoloxLevelLossValues::*field; /**< Where the loss reads it. */
        };

        /** @brief Lists every kind of leaf; the last two are read with L1 only. */
        constexpr LeafColumn K_LEAVES[] = {
            {YoloxLeafKind::Grid, "grid", 2, &YoloxLevelLossValues::grid},
            {YoloxLeafKind::BoxMask, "box_mask", 4, &YoloxLevelLossValues::box_mask},
            {YoloxLeafKind::BoxTargets, "box_targets", 4, &YoloxLevelLossValues::box_targets},
            {YoloxLeafKind::BoxWeights, "box_weights", 1, &YoloxLevelLossValues::box_weights},
            {YoloxLeafKind::ObjectnessTargets, "objectness_targets", 1,
             &YoloxLevelLossValues::objectness_targets},
            {YoloxLeafKind::ObjectnessWeights, "objectness_weights", 1,
             &YoloxLevelLossValues::objectness_weights},
            {YoloxLeafKind::ClassTargets, "class_targets", 0,
             &YoloxLevelLossValues::class_targets},
            {YoloxLeafKind::ClassWeights, "class_weights", 0,
             &YoloxLevelLossValues::class_weights},
            {YoloxLeafKind::L1Targets, "l1_targets", 4, &YoloxLevelLossValues::l1_targets},
            {YoloxLeafKind::L1Weights, "l1_weights", 4, &YoloxLevelLossValues::l1_weights},
        };

        /** @brief Pairs the name a term is kept and published under with its id. */
        using TermColumn = std::pair<std::string_view, Graph::ValueID YoloxLossTermIDs::*>;

        /** @brief Lists the terms the trace keeps and the metrics publish. */
        constexpr TermColumn K_TERMS[] = {
            {K_YOLOX_BOX_VALUE, &YoloxLossTermIDs::box},
            {K_YOLOX_OBJECTNESS_VALUE, &YoloxLossTermIDs::objectness},
            {K_YOLOX_CLASSES_VALUE, &YoloxLossTermIDs::classes},
            {K_YOLOX_L1_VALUE, &YoloxLossTermIDs::l1},
        };

        /** @brief Returns the column of @p kind. */
        [[nodiscard]] const LeafColumn& column_of(YoloxLeafKind kind) noexcept
        {
            for (const LeafColumn& column : K_LEAVES)
            {
                if (column.kind == kind)
                    return column;
            }
            SA_FATAL_IF(true, "a YOLOX leaf of no known kind");
            return K_LEAVES[0];
        }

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
    } // namespace

    Result<YoloxObjective> YoloxObjective::make(YoloxModelFacts facts,
                                                Detect::Yolox::YoloxTask task,
                                                std::int64_t batch, YoloxLossSettings settings,
                                                bool reads_sample_weight) noexcept
    {
        SA_FAIL_IF(batch < 1, StatusCode::InvalidDescription,
                   "a YOLOX objective needs a batch of at least 1; got {}", batch);
        SA_FAIL_IF(facts.levels.empty() || facts.ports.size() != facts.levels.size()
                       || facts.classes < 1,
                   StatusCode::InvalidDescription,
                   "a YOLOX objective needs at least one level and one class");
        SA_TRY(validate_yolox_loss_settings(settings));

        return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return YoloxObjective(std::move(facts), std::move(task), batch, settings,
                                  reads_sample_weight);
        });
    }

    YoloxObjective::YoloxObjective(YoloxModelFacts facts, Detect::Yolox::YoloxTask task,
                                   std::int64_t batch, YoloxLossSettings settings,
                                   bool reads_sample_weight)
        : facts_(std::move(facts)),
          task_(std::move(task)),
          batch_(batch),
          settings_(settings),
          reads_sample_weight_(reads_sample_weight)
    {
        for (std::size_t level = 0; level < facts_.levels.size(); ++level)
        {
            const Detect::Yolox::YoloxGrid& grid = facts_.levels[level];
            for (const LeafColumn& column : K_LEAVES)
            {
                const bool is_l1 = column.kind == YoloxLeafKind::L1Targets
                                || column.kind == YoloxLeafKind::L1Weights;
                if (is_l1 && settings_.l1_epochs == 0)
                    continue;

                const std::int64_t channels =
                    column.channels == 0 ? facts_.classes : column.channels;
                leaves_.push_back(YoloxLeaf{
                    column.kind, level,
                    "yolox." + std::string(column.name) + ".level" + std::to_string(level),
                    Shape{batch_, grid.height, grid.width, channels}});
            }
        }
    }

    void YoloxObjective::declare(const Graph::GraphBuilder& builder,
                                 Train::ObjectiveLeaves& leaves) const
    {
        for (const YoloxLeaf& leaf : leaves_)
            leaves.add(leaf.role, builder.input(leaf.shape, leaf.role, DType::Float32));

        leaves.add(K_YOLOX_FOREGROUND_ROLE,
                   builder.input(Shape{1}, std::string(K_YOLOX_FOREGROUND_ROLE),
                                 DType::Float32));
        if (settings_.l1_epochs > 0)
        {
            leaves.add(K_YOLOX_L1_SWITCH_ROLE,
                       builder.input(Shape{1}, std::string(K_YOLOX_L1_SWITCH_ROLE),
                                     DType::Float32));
        }
        if (reads_sample_weight_)
        {
            leaves.require(Data::TargetDescription{
                std::string(Data::K_ROLE_SAMPLE_WEIGHT), Shape{}, DType::Float32, 0});
            leaves.accept(Data::K_ROLE_SAMPLE_WEIGHT);
        }
    }

    Result<Train::LossTrace> YoloxObjective::loss(const Graph::GraphBuilder& builder,
                                                  const Graph::Graph& graph,
                                                  const NN::ModelOutputs& outputs,
                                                  const Train::ObjectiveLeaves& leaves) const
    {
        YoloxLossValues values;
        values.levels.resize(facts_.levels.size());
        for (std::size_t level = 0; level < facts_.levels.size(); ++level)
        {
            values.levels[level].boxes = port_of(outputs, facts_.ports[level].boxes);
            values.levels[level].objectness = port_of(outputs, facts_.ports[level].objectness);
            values.levels[level].classes = port_of(outputs, facts_.ports[level].classes);
        }
        for (const YoloxLeaf& leaf : leaves_)
            values.levels[leaf.level].*column_of(leaf.kind).field = leaves.at(leaf.role);

        values.foreground_count = leaves.at(K_YOLOX_FOREGROUND_ROLE);
        if (settings_.l1_epochs > 0)
            values.l1_switch = leaves.at(K_YOLOX_L1_SWITCH_ROLE);

        SA_TRY_ASSIGN(const YoloxLossTermIDs ids,
                      emit_yolox_detection_loss(builder, graph, values, settings_.box_gain));

        Train::LossTrace trace(ids.total);
        for (const auto& [name, member] : K_TERMS)
        {
            if (ids.*member != Graph::K_NO_VALUE)
                trace.add(name, ids.*member);
        }
        return trace;
    }

    Result<NN::ModelOutputs> YoloxObjective::declare_metric_values(
        const Graph::GraphBuilder&, const NN::ModelOutputs&, const Train::LossTrace& trace) const
    {
        NN::ModelOutputs values;
        for (const auto& [name, member] : K_TERMS)
        {
            // An evaluation graph passes the empty trace, which keeps no term.
            if (!trace.has(name))
                continue;

            SA_TRY(::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                            [&values, &trace, name = name]() -> Status
            {
                return values.add(std::string(name), trace.at(name));
            }));
        }
        return Result<NN::ModelOutputs>(std::move(values));
    }

    std::string_view YoloxObjective::name() const noexcept
    {
        return K_YOLOX_OBJECTIVE_TYPE;
    }

    const std::vector<YoloxLeaf>& YoloxObjective::leaves() const noexcept
    {
        return leaves_;
    }

    const YoloxModelFacts& YoloxObjective::facts() const noexcept
    {
        return facts_;
    }

    const Detect::Yolox::YoloxTask& YoloxObjective::task() const noexcept
    {
        return task_;
    }

    std::int64_t YoloxObjective::batch() const noexcept
    {
        return batch_;
    }

    const YoloxLossSettings& YoloxObjective::settings() const noexcept
    {
        return settings_;
    }

    bool YoloxObjective::reads_sample_weight() const noexcept
    {
        return reads_sample_weight_;
    }

    YoloxLossTerms yolox_loss_terms(const StepLosses& losses) noexcept
    {
        YoloxLossTerms terms;
        terms.total = losses.total;
        terms.box = losses.value_of(K_YOLOX_BOX_VALUE);
        terms.objectness = losses.value_of(K_YOLOX_OBJECTNESS_VALUE);
        terms.classes = losses.value_of(K_YOLOX_CLASSES_VALUE);
        terms.l1 = losses.value_of(K_YOLOX_L1_VALUE);
        return terms;
    }

} // namespace SushiAI::Vision::Training
