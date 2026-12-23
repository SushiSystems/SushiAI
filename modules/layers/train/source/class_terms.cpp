/**************************************************************************/
/* class_terms.cpp                                                        */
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
 * @file class_terms.cpp
 * @brief Implements the per-class terms of the classification losses.
 * @author Mustafa Garip
 */

#include <SushiAI/train/class_terms.hpp>

#include <cmath>
#include <utility>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/dense_losses.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief The smallest base a power is taken of, so its gradient stays finite. */
            constexpr double K_SMALLEST_BASE = 1e-7;

            /** @brief Emits max(@p values, K_SMALLEST_BASE) to the power @p exponent. */
            [[nodiscard]] Graph::Traced emit_bounded_power(const Graph::GraphBuilder& builder,
                                                           const Graph::Traced& values,
                                                           double exponent) noexcept
            {
                const Graph::Traced floor = builder.constant_like(values, K_SMALLEST_BASE);

                return builder.pow(builder.maximum(values, floor), exponent);
            }

            /** @brief Sigmoid cross entropy of every class. */
            class LogisticTerms final : public ClassTerms
            {
                public:
                    [[nodiscard]] Graph::Traced emit(
                        const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                        Graph::ValueID logits, Graph::ValueID targets) const noexcept override
                    {
                        return emit_logistic_terms(builder, graph, logits, targets);
                    }

                    [[nodiscard]] bool averages_classes() const noexcept override { return true; }
            };

            /** @brief Sigmoid focal terms. */
            class SigmoidFocalTerms final : public ClassTerms
            {
                public:
                    SigmoidFocalTerms(double gamma, double alpha) noexcept
                        : gamma_(gamma), alpha_(alpha)
                    {

                    }

                    [[nodiscard]] Graph::Traced emit(
                        const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                        Graph::ValueID logits, Graph::ValueID targets) const noexcept override
                    {
                        const Graph::Traced entropy =
                            emit_logistic_terms(builder, graph, logits, targets);
                        const Graph::Traced p = builder.sigmoid(logits);

                        // 1 - p_t = y + p - 2 y p, for hard and soft targets alike.
                        const Graph::Traced miss =
                            builder.sub(builder.add(targets, p),
                                        builder.scale(builder.mul(targets, p), 2.0));
                        const Graph::Traced balance = builder.add(
                            builder.constant_like(targets, 1.0 - alpha_),
                            builder.scale(targets, 2.0 * alpha_ - 1.0));
                        const Graph::Traced weighted = builder.mul(balance, entropy);
                        if (gamma_ == 0.0)
                            return weighted;

                        return builder.mul(weighted, emit_bounded_power(builder, miss, gamma_));
                    }

                    [[nodiscard]] bool averages_classes() const noexcept override { return true; }

                private:
                    double gamma_ = 0.0;
                    double alpha_ = 0.0;
            };

            /** @brief Softmax focal terms. */
            class SoftmaxFocalTerms final : public ClassTerms
            {
                public:
                    explicit SoftmaxFocalTerms(double gamma) noexcept : gamma_(gamma)
                    {

                    }

                    [[nodiscard]] Graph::Traced emit(
                        const Graph::GraphBuilder& builder, const Graph::Graph&,
                        Graph::ValueID logits, Graph::ValueID targets) const noexcept override
                    {
                        const Graph::Traced log_p = builder.log_softmax(logits);
                        const Graph::Traced entropy =
                            builder.scale(builder.mul(targets, log_p), -1.0);
                        if (gamma_ == 0.0)
                            return entropy;

                        const Graph::Traced p = builder.exp(log_p);
                        const Graph::Traced miss =
                            builder.sub(builder.constant_like(p, 1.0), p);

                        return builder.mul(entropy, emit_bounded_power(builder, miss, gamma_));
                    }

                    [[nodiscard]] bool averages_classes() const noexcept override { return false; }

                private:
                    double gamma_ = 0.0;
            };

            /** @brief Varifocal terms. */
            class VarifocalTerms final : public ClassTerms
            {
                public:
                    VarifocalTerms(double alpha, double gamma) noexcept
                        : alpha_(alpha), gamma_(gamma)
                    {

                    }

                    [[nodiscard]] Graph::Traced emit(
                        const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                        Graph::ValueID logits, Graph::ValueID targets) const noexcept override
                    {
                        const Graph::Traced entropy =
                            emit_logistic_terms(builder, graph, logits, targets);
                        const Graph::Traced p = builder.sigmoid(logits);
                        const Graph::Traced negative_weight = gamma_ == 0.0
                            ? builder.constant_like(p, alpha_)
                            : builder.scale(emit_bounded_power(builder, p, gamma_), alpha_);

                        // A quality of 0 marks a negative, which is down-weighted by its score.
                        const Graph::Traced is_negative = builder.less_equal(
                            targets, builder.constant_like(targets, 0.0));
                        const Graph::Traced weight =
                            builder.select(is_negative, negative_weight, targets);

                        return builder.mul(weight, entropy);
                    }

                    [[nodiscard]] bool averages_classes() const noexcept override { return true; }

                private:
                    double alpha_ = 0.0;
                    double gamma_ = 0.0;
            };

            /** @brief Softmax cross-entropy terms. */
            class CrossEntropyTerms final : public ClassTerms
            {
                public:
                    [[nodiscard]] Graph::Traced emit(
                        const Graph::GraphBuilder& builder, const Graph::Graph&,
                        Graph::ValueID logits, Graph::ValueID targets) const noexcept override
                    {
                        return builder.scale(
                            builder.mul(targets, builder.log_softmax(logits)), -1.0);
                    }

                    [[nodiscard]] bool averages_classes() const noexcept override { return false; }
            };

            /** @brief Symmetric cross-entropy terms. */
            class SymmetricCrossEntropyTerms final : public ClassTerms
            {
                public:
                    SymmetricCrossEntropyTerms(double alpha, double beta,
                                               double log_zero) noexcept
                        : alpha_(alpha), beta_(beta), log_zero_(log_zero)
                    {

                    }

                    [[nodiscard]] Graph::Traced emit(
                        const Graph::GraphBuilder& builder, const Graph::Graph&,
                        Graph::ValueID logits, Graph::ValueID targets) const noexcept override
                    {
                        const Graph::Traced log_p = builder.log_softmax(logits);
                        const Graph::Traced forward =
                            builder.scale(builder.mul(targets, log_p), -alpha_);

                        // A target below e^log_zero, 0 included, reads as log_zero.
                        const Graph::Traced floor =
                            builder.constant_like(targets, std::exp(log_zero_));
                        const Graph::Traced log_y =
                            builder.log(builder.maximum(targets, floor));
                        const Graph::Traced reverse = builder.scale(
                            builder.mul(builder.exp(log_p), log_y), -beta_);

                        return builder.add(forward, reverse);
                    }

                    [[nodiscard]] bool averages_classes() const noexcept override { return false; }

                private:
                    double alpha_ = 0.0;
                    double beta_ = 0.0;
                    double log_zero_ = 0.0;
            };

            /** @brief Generalised cross-entropy terms. */
            class GeneralizedCrossEntropyTerms final : public ClassTerms
            {
                public:
                    explicit GeneralizedCrossEntropyTerms(double q) noexcept : q_(q)
                    {

                    }

                    [[nodiscard]] Graph::Traced emit(
                        const Graph::GraphBuilder& builder, const Graph::Graph&,
                        Graph::ValueID logits, Graph::ValueID targets) const noexcept override
                    {
                        const Graph::Traced log_p = builder.log_softmax(logits);
                        const Graph::Traced p_to_q = builder.exp(builder.scale(log_p, q_));
                        const Graph::Traced shortfall =
                            builder.sub(builder.constant_like(p_to_q, 1.0), p_to_q);

                        return builder.scale(builder.mul(targets, shortfall), 1.0 / q_);
                    }

                    [[nodiscard]] bool averages_classes() const noexcept override { return false; }

                private:
                    double q_ = 0.0;
            };

            /** @brief Returns whether @p value is finite and at least 0. */
            [[nodiscard]] bool is_nonnegative(double value) noexcept
            {
                return std::isfinite(value) && value >= 0.0;
            }

            /** @brief Allocates one Terms from @p arguments behind the interface. */
            template <typename Terms, typename... Arguments>
            [[nodiscard]] Result<std::unique_ptr<const ClassTerms>> make_terms(
                Arguments... arguments) noexcept
            {
                return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
                {
                    return std::unique_ptr<const ClassTerms>(
                        std::make_unique<Terms>(arguments...));
                });
            }
        } // namespace

        Result<std::unique_ptr<const ClassTerms>> make_logistic_terms() noexcept
        {
            return make_terms<LogisticTerms>();
        }

        Result<std::unique_ptr<const ClassTerms>> make_sigmoid_focal_terms(double gamma,
                                                                           double alpha) noexcept
        {
            SA_FAIL_IF(!is_nonnegative(gamma) || !(alpha >= 0.0 && alpha <= 1.0),
                       StatusCode::InvalidDescription,
                       "A sigmoid focal loss takes a gamma of at least 0 and an alpha in [0, 1]; "
                       "got {} and {}",
                       gamma, alpha);

            return make_terms<SigmoidFocalTerms>(gamma, alpha);
        }

        Result<std::unique_ptr<const ClassTerms>> make_softmax_focal_terms(double gamma) noexcept
        {
            SA_FAIL_IF(!is_nonnegative(gamma), StatusCode::InvalidDescription,
                       "A softmax focal loss takes a gamma of at least 0; got {}", gamma);

            return make_terms<SoftmaxFocalTerms>(gamma);
        }

        Result<std::unique_ptr<const ClassTerms>> make_varifocal_terms(double alpha,
                                                                       double gamma) noexcept
        {
            SA_FAIL_IF(!is_nonnegative(alpha) || !is_nonnegative(gamma),
                       StatusCode::InvalidDescription,
                       "A varifocal loss takes an alpha and a gamma of at least 0; got {} and {}",
                       alpha, gamma);

            return make_terms<VarifocalTerms>(alpha, gamma);
        }

        Result<std::unique_ptr<const ClassTerms>> make_cross_entropy_terms() noexcept
        {
            return make_terms<CrossEntropyTerms>();
        }

        Result<std::unique_ptr<const ClassTerms>> make_symmetric_cross_entropy_terms(
            double alpha, double beta, double log_zero) noexcept
        {
            SA_FAIL_IF(!is_nonnegative(alpha) || !is_nonnegative(beta)
                       || !(std::isfinite(log_zero) && log_zero < 0.0),
                       StatusCode::InvalidDescription,
                       "A symmetric cross entropy takes an alpha and a beta of at least 0 and a "
                       "log_zero below 0; got {}, {} and {}",
                       alpha, beta, log_zero);

            return make_terms<SymmetricCrossEntropyTerms>(alpha, beta, log_zero);
        }

        Result<std::unique_ptr<const ClassTerms>> make_generalized_cross_entropy_terms(
            double q) noexcept
        {
            SA_FAIL_IF(!(q > 0.0 && q <= 1.0), StatusCode::InvalidDescription,
                       "A generalised cross entropy takes a q in (0, 1]; got {}", q);

            return make_terms<GeneralizedCrossEntropyTerms>(q);
        }

    } // namespace Train
} // namespace SushiAI
