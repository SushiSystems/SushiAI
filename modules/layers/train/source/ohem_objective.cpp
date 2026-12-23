/**************************************************************************/
/* ohem_objective.cpp                                                     */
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
 * @file ohem_objective.cpp
 * @brief Implements online hard example mining and its factory.
 * @author Mustafa Garip
 */

#include <SushiAI/train/ohem_objective.hpp>

#include <cmath>
#include <string>
#include <utility>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/hard_mining.hpp>
#include <SushiAI/train/objective_epoch.hpp>
#include <SushiAI/train/objective_registry.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Names the key that states the share of the rows kept. */
            constexpr std::string_view K_KEEP_FRACTION_KEY = "keep_fraction";

            /** @brief Names the key that states the objective to mine. */
            constexpr std::string_view K_MINED_LOSS_KEY = "loss";

            /** @brief Lists every key of an "ohem" section. */
            constexpr std::string_view K_OHEM_KEYS[] = {K_KEEP_FRACTION_KEY, K_MINED_LOSS_KEY};
        } // namespace

        Result<std::unique_ptr<OhemObjective>> OhemObjective::make(
            std::unique_ptr<Objective> mined, double keep_fraction) noexcept
        {
            SA_FATAL_IF(mined == nullptr, "Hard example mining needs an objective");
            SA_FAIL_IF(!(keep_fraction > 0.0 && keep_fraction <= 1.0),
                       StatusCode::InvalidDescription,
                       "Hard example mining keeps a fraction in (0, 1]; got {}", keep_fraction);

            const auto* const rows = dynamic_cast<const RowLossSource*>(mined.get());
            SA_FAIL_IF(rows == nullptr || !mined->is_fed_by_batch(),
                       StatusCode::InvalidDescription,
                       "Hard example mining cannot mine '{}', which states no loss per row",
                       mined->name());

            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<OhemObjective>(
                    new OhemObjective(std::move(mined), *rows, keep_fraction));
            });
        }

        OhemObjective::OhemObjective(std::unique_ptr<Objective> mined, const RowLossSource& rows,
                                     double keep_fraction) noexcept
            : mined_(std::move(mined)), rows_(&rows), keep_fraction_(keep_fraction)
        {

        }

        void OhemObjective::declare(const Graph::GraphBuilder& builder,
                                    ObjectiveLeaves& leaves) const
        {
            mined_->declare(builder, leaves);
        }

        Result<LossTrace> OhemObjective::loss(
            const Graph::GraphBuilder& builder, const Graph::Graph& graph,
            const NN::ModelOutputs& outputs, const ObjectiveLeaves& leaves) const
        {
            SA_TRY_ASSIGN(RowLosses rows, rows_->row_losses(builder, graph, outputs, leaves));
            SA_TRY_ASSIGN(const Graph::ValueID mined,
                          emit_hardest_mean(builder, graph, rows.values, rows.weights,
                                            keep_fraction_));

            LossTrace trace(mined);
            trace.add_term(std::move(rows.kept));

            return trace;
        }

        Result<NN::ModelOutputs> OhemObjective::declare_metric_values(
            const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs,
            const LossTrace& trace) const
        {
            return mined_->declare_metric_values(builder, outputs, trace.term(0));
        }

        Status OhemObjective::feed(const Data::Batch& batch, const ObjectiveLeaves& leaves,
                                   Graph::TensorPool& pool) const
        {
            return mined_->feed(batch, leaves, pool);
        }

        Status OhemObjective::measure(const StepView& step, Metrics& metrics) const
        {
            return mined_->measure(step, metrics);
        }

        SushiRuntime::span<const std::string_view> OhemObjective::metric_names() const noexcept
        {
            return mined_->metric_names();
        }

        void OhemObjective::begin_epoch(std::int64_t epoch) const noexcept
        {
            begin_objective_epoch(*mined_, epoch);
        }

        Result<std::unique_ptr<Objective>> make_ohem(const ObjectiveContext& given,
                                                     const Config::Value& attributes,
                                                     std::string_view context) noexcept
        {
            const Config::SectionReader reader(attributes, context);
            SA_TRY(reader.check_keys(Config::KeySpan(K_OHEM_KEYS, 2)));

            SA_TRY_ASSIGN(const Config::Value* const stated,
                          reader.find(K_KEEP_FRACTION_KEY));
            SA_TRY_ASSIGN(const double keep_fraction,
                          Config::read_real(*stated, reader.member(K_KEEP_FRACTION_KEY)));
            SA_TRY_ASSIGN(const Config::Value* const loss,
                          reader.find_of(K_MINED_LOSS_KEY, Config::Kind::Object));

            const std::string where = reader.member(K_MINED_LOSS_KEY);
            SA_TRY_ASSIGN(std::unique_ptr<Objective> mined,
                          make_described_objective(given, *loss, where));
            SA_TRY_ASSIGN(std::unique_ptr<OhemObjective> made,
                          OhemObjective::make(std::move(mined), keep_fraction));
            std::unique_ptr<Objective> base = std::move(made);

            return std::move(base);
        }

    } // namespace Train
} // namespace SushiAI
