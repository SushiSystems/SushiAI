/**************************************************************************/
/* augmix_jsd_objective.hpp                                               */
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
 * @file augmix_jsd_objective.hpp
 * @brief Declares AugMix's consistency objective over a clean row and two augmented ones.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/train/batch_fed.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/objective_context.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names the objective type of a training file. */
        inline constexpr std::string_view K_AUGMIX_JSD_TYPE = "augmix_jsd";

        /**
         * @brief Cross entropy of the clean rows plus lambda times the Jensen-Shannon
         *        divergence of each group (Hendrycks et al.).
         *
         * Rows come in threes of one sample: the clean one, then two augmented, as a
         * "repeated" sampler with 3 copies beside an "augmix" stage with keep_first_copy
         * gives them. The batch size is a multiple of 3.
         */
        class AugMixJsdObjective final : public Objective, public BatchFed
        {
            public:
                /**
                 * @brief Builds the objective.
                 * @param weight Lambda, at least 0; the paper's is 12.
                 * @return It, or InvalidDescription for a batch that is no multiple of 3, a
                 *         class count below 2, a negative weight or a type mask.
                 */
                [[nodiscard]] static Result<std::unique_ptr<AugMixJsdObjective>> make(
                    std::int64_t batch, std::int64_t classes, double weight, DType dtype,
                    ObjectiveSelection selection) noexcept;

                void declare(const Graph::GraphBuilder& builder,
                             ObjectiveLeaves& leaves) const override;

                [[nodiscard]] Result<LossTrace> loss(
                    const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                    const NN::ModelOutputs& outputs, const ObjectiveLeaves& leaves) const override;

                /**
                 * @brief Writes the clean rows' one-hot targets and the group means.
                 * @return Incompatible for a group whose three labels differ, as an order
                 *         that does not repeat samples gives.
                 */
                [[nodiscard]] Status feed(const Data::Batch& batch, const ObjectiveLeaves& leaves,
                                          Graph::TensorPool& pool) const override;

                /** @brief Appends "accuracy" over the clean rows. */
                [[nodiscard]] Status measure(const StepView& step,
                                             Metrics& metrics) const override;

                [[nodiscard]] SushiRuntime::span<const std::string_view> metric_names()
                    const noexcept override;

                std::string_view name() const noexcept override { return K_AUGMIX_JSD_TYPE; }

            private:
                /** @brief Stores values make() has checked. */
                AugMixJsdObjective(std::int64_t batch, std::int64_t classes, double weight,
                                   DType dtype, ObjectiveSelection selection) noexcept
                    : batch_(batch), classes_(classes), weight_(weight), dtype_(dtype),
                      selection_(std::move(selection))
                {

                }

                /// @brief Holds the rows of a step, a multiple of 3.
                std::int64_t batch_;

                /// @brief Holds the classes.
                std::int64_t classes_;

                /// @brief Holds lambda.
                double weight_;

                /// @brief Holds the element type of the leaves.
                DType dtype_;

                /// @brief Holds the output and the target role read.
                ObjectiveSelection selection_;
        };

        /** @brief Builds "augmix_jsd" from its section: "lambda" and the selection keys. */
        [[nodiscard]] Result<std::unique_ptr<Objective>> make_augmix_jsd(
            const ObjectiveContext& given, const Config::Value& attributes,
            std::string_view context) noexcept;
    } // namespace Train
} // namespace SushiAI
