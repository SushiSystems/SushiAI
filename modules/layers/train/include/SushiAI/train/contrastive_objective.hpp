/**************************************************************************/
/* contrastive_objective.hpp                                              */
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
 * @file contrastive_objective.hpp
 * @brief Declares the objective that trains paired embeddings with InfoNCE or SigLIP.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/batch_fed.hpp>
#include <SushiAI/train/contrastive_logits.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/train/pair_losses.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names the InfoNCE objective of a training file. */
        inline constexpr std::string_view K_INFONCE_TYPE = "infonce";

        /** @brief Names the SigLIP objective of a training file. */
        inline constexpr std::string_view K_SIGLIP_TYPE = "siglip";

        /**
         * @brief Minimises a pair loss over the similarities of two embeddings.
         *
         * Temperature and bias are numbers of the objective section, or the columns a
         * "logit_scale" row of the model publishes, which the optimizer then trains.
         */
        class ContrastiveObjective final : public Objective, public BatchFed
        {
            public:
                /**
                 * @brief Builds the objective of @p loss over @p batch rows.
                 * @param name The type a report prints, a literal that outlives the object.
                 * @return It, or what ContrastiveLogits::check() refuses.
                 */
                [[nodiscard]] static Result<std::unique_ptr<ContrastiveObjective>> make(
                    std::int64_t batch, ContrastiveSources sources, PairLoss loss,
                    std::string_view name) noexcept;

                void declare(const Graph::GraphBuilder& builder,
                             ObjectiveLeaves& leaves) const override;

                [[nodiscard]] Result<LossTrace> loss(
                    const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                    const NN::ModelOutputs& outputs, const ObjectiveLeaves& leaves) const override;

                /** @brief Publishes the forward logits as "contrastive_logits". */
                [[nodiscard]] Result<NN::ModelOutputs> declare_metric_values(
                    const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs,
                    const LossTrace& trace) const override;

                /** @brief Writes the pair matrices; no batch role is read. */
                [[nodiscard]] Status feed(const Data::Batch& batch, const ObjectiveLeaves& leaves,
                                          Graph::TensorPool& pool) const override;

                /** @brief Appends "accuracy": the rows whose positive has the largest logit. */
                [[nodiscard]] Status measure(const StepView& step,
                                             Metrics& metrics) const override;

                [[nodiscard]] SushiRuntime::span<const std::string_view> metric_names()
                    const noexcept override;

                std::string_view name() const noexcept override { return name_; }

            private:
                /** @brief Stores values make() has checked. */
                ContrastiveObjective(ContrastiveLogits logits, PairLoss loss,
                                     std::string_view name) noexcept;

                ContrastiveLogits logits_;

                PairLoss loss_;

                std::string_view name_;
        };

        /**
         * @brief Builds InfoNCE from "output", "partner_output", "scale_output",
         *        "temperature" (0.07) and "positives" ("diagonal" or "adjacent").
         */
        [[nodiscard]] Result<std::unique_ptr<Objective>> make_info_nce(
            const ObjectiveContext& given, const Config::Value& attributes,
            std::string_view context) noexcept;

        /** @brief Builds SigLIP from the keys of make_info_nce(), "bias_output" and "bias". */
        [[nodiscard]] Result<std::unique_ptr<Objective>> make_sig_lip(
            const ObjectiveContext& given, const Config::Value& attributes,
            std::string_view context) noexcept;

    } // namespace Train
} // namespace SushiAI
