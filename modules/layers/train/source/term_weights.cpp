/**************************************************************************/
/* term_weights.cpp                                                       */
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
 * @file term_weights.cpp
 * @brief Implements the constant weights of a composite objective.
 * @author Mustafa Garip
 */

#include <SushiAI/train/term_weights.hpp>

#include <utility>

#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Weights that never change. */
            class FixedTermWeights final : public TermWeights
            {
                public:
                    explicit FixedTermWeights(std::vector<double> weights) noexcept
                        : weights_(std::move(weights))
                    {

                    }

                    void declare(const Graph::GraphBuilder&, ObjectiveLeaves&) const override
                    {

                    }

                    [[nodiscard]] Graph::Traced weigh(
                        const Graph::GraphBuilder& builder, const Graph::Graph&,
                        Graph::ValueID loss, std::size_t index,
                        const ObjectiveLeaves&) const noexcept override
                    {
                        const double weight = weights_[index];
                        if (weight == 1.0)
                            return loss;

                        return builder.scale(loss, weight);
                    }

                    [[nodiscard]] Status feed(const ObjectiveLeaves&,
                                              Graph::TensorPool&) const override
                    {
                        return Status();
                    }

                private:
                    std::vector<double> weights_;
            };
        } // namespace

        Result<std::unique_ptr<const TermWeights>> make_fixed_term_weights(
            std::vector<double> weights) noexcept
        {
            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<const TermWeights>(
                    std::make_unique<FixedTermWeights>(std::move(weights)));
            });
        }

    } // namespace Train
} // namespace SushiAI
