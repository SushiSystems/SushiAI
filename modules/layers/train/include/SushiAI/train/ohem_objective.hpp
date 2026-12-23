/**************************************************************************/
/* ohem_objective.hpp                                                     */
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
 * @file ohem_objective.hpp
 * @brief Declares online hard example mining over an objective with row losses.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/data/epoch.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/batch_fed.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/train/row_loss_source.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Holds the "type" a training file states for hard example mining. */
        inline constexpr std::string_view K_OHEM_TYPE = "ohem";

        /**
         * @brief Trains on the hardest rows of another objective's loss (Shrivastava et al.,
         *        2016), a row being a sample or a pixel.
         *
         * The mined objective declares the leaves, feeds them and measures; this one replaces
         * its mean over the rows with the mean over the hardest of them.
         */
        class OhemObjective final : public Objective, public Data::EpochAware, public BatchFed
        {
            public:
                /**
                 * @brief Builds the miner of @p mined.
                 * @param mined An objective that is a RowLossSource and is fed from a batch.
                 * @param keep_fraction The share of the rows kept, in (0, 1].
                 * @return The objective, or InvalidDescription for a fraction out of range or
                 *         an objective with no row losses or its own step.
                 */
                [[nodiscard]] static Result<std::unique_ptr<OhemObjective>> make(
                    std::unique_ptr<Objective> mined, double keep_fraction) noexcept;

                void declare(const Graph::GraphBuilder& builder,
                             ObjectiveLeaves& leaves) const override;

                [[nodiscard]] Result<LossTrace> loss(
                    const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                    const NN::ModelOutputs& outputs,
                    const ObjectiveLeaves& leaves) const override;

                [[nodiscard]] Result<NN::ModelOutputs> declare_metric_values(
                    const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs,
                    const LossTrace& trace) const override;

                [[nodiscard]] Status feed(const Data::Batch& batch, const ObjectiveLeaves& leaves,
                                          Graph::TensorPool& pool) const override;

                [[nodiscard]] Status measure(const StepView& step,
                                             Metrics& metrics) const override;

                [[nodiscard]] SushiRuntime::span<const std::string_view> metric_names()
                    const noexcept override;

                std::string_view name() const noexcept override { return K_OHEM_TYPE; }

                void begin_epoch(std::int64_t epoch) const noexcept override;

            private:
                OhemObjective(std::unique_ptr<Objective> mined, const RowLossSource& rows,
                              double keep_fraction) noexcept;

                std::unique_ptr<Objective> mined_;
                const RowLossSource* rows_;
                double keep_fraction_;
        };

        /**
         * @brief Builds an OhemObjective from "keep_fraction" and "loss", an objective section
         *        with its "type".
         * @param given Its registry holds the row of the mined type.
         */
        [[nodiscard]] Result<std::unique_ptr<Objective>> make_ohem(
            const ObjectiveContext& given, const Config::Value& attributes,
            std::string_view context) noexcept;

    } // namespace Train
} // namespace SushiAI
