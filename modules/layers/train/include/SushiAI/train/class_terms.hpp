/**************************************************************************/
/* class_terms.hpp                                                        */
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
 * @file class_terms.hpp
 * @brief Declares the per-class terms of a classification loss and the losses it ships.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Emits the [N, C] terms of one loss from [N, C] logits and targets. */
        class ClassTerms
        {
            public:
                virtual ~ClassTerms() = default;

                /** @brief Emits the [N, C] terms of @p logits against @p targets. */
                [[nodiscard]] virtual Graph::Traced emit(
                    const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                    Graph::ValueID logits, Graph::ValueID targets) const noexcept = 0;

                /** @brief Returns whether a sample's loss is the mean of its terms, not the sum. */
                [[nodiscard]] virtual bool averages_classes() const noexcept = 0;
        };

        /** @brief Returns the sigmoid cross entropy of every class against its target. */
        [[nodiscard]] Result<std::unique_ptr<const ClassTerms>> make_logistic_terms() noexcept;

        /**
         * @brief Returns sigmoid focal terms, alpha_t (1 - p_t)^gamma times the cross entropy.
         * @param gamma Finite and at least 0.
         * @param alpha The share of the positive class, in [0, 1].
         * @return The terms, or InvalidDescription for a value out of range.
         */
        [[nodiscard]] Result<std::unique_ptr<const ClassTerms>> make_sigmoid_focal_terms(
            double gamma, double alpha) noexcept;

        /**
         * @brief Returns softmax focal terms, -y (1 - p)^gamma log p.
         * @param gamma Finite and at least 0.
         * @return The terms, or InvalidDescription for a value out of range.
         */
        [[nodiscard]] Result<std::unique_ptr<const ClassTerms>> make_softmax_focal_terms(
            double gamma) noexcept;

        /**
         * @brief Returns varifocal terms: cross entropy against the quality q, weighted by q
         *        where q > 0 and by alpha p^gamma where q = 0.
         * @param alpha Finite and at least 0.
         * @param gamma Finite and at least 0.
         * @return The terms, or InvalidDescription for a value out of range.
         */
        [[nodiscard]] Result<std::unique_ptr<const ClassTerms>> make_varifocal_terms(
            double alpha, double gamma) noexcept;

        /** @brief Returns softmax cross-entropy terms, -y log p. */
        [[nodiscard]] Result<std::unique_ptr<const ClassTerms>> make_cross_entropy_terms() noexcept;

        /**
         * @brief Returns symmetric cross-entropy terms, -alpha y log p - beta p log y.
         * @param alpha The weight of the cross entropy, finite and at least 0.
         * @param beta The weight of the reverse term, finite and at least 0.
         * @param log_zero The value log y takes for a target of 0, finite and below 0.
         * @return The terms, or InvalidDescription for a value out of range.
         */
        [[nodiscard]] Result<std::unique_ptr<const ClassTerms>> make_symmetric_cross_entropy_terms(
            double alpha, double beta, double log_zero) noexcept;

        /**
         * @brief Returns generalised cross-entropy terms, y (1 - p^q) / q.
         * @param q In (0, 1].
         * @return The terms, or InvalidDescription for a value out of range.
         */
        [[nodiscard]] Result<std::unique_ptr<const ClassTerms>>
            make_generalized_cross_entropy_terms(double q) noexcept;

    } // namespace Train
} // namespace SushiAI
