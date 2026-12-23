/**************************************************************************/
/* margin_terms.cpp                                                       */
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
 * @file margin_terms.cpp
 * @brief Implements the terms of the cosine margin losses.
 * @author Mustafa Garip
 */

#include <SushiAI/train/margin_terms.hpp>

#include <cmath>

#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief The smallest squared sine, which keeps the gradient at cos = 1 finite. */
            constexpr double K_SMALLEST_SQUARED_SINE = 1e-7;

            /** @brief Half of pi, the bound of an angular margin. */
            constexpr double K_HALF_PI = 1.5707963267948966;

            /**
             * @brief Cross entropy of scaled cosines whose target entries are penalised.
             *
             * The logits are the [N, C] cosines of a CosineLinear head.
             */
            class MarginTerms : public ClassTerms
            {
                public:
                    explicit MarginTerms(double scale) noexcept : scale_(scale)
                    {

                    }

                    [[nodiscard]] Graph::Traced emit(
                        const Graph::GraphBuilder& builder, const Graph::Graph&,
                        Graph::ValueID logits, Graph::ValueID targets) const noexcept final
                    {
                        const Graph::Traced cosines = logits;
                        const Graph::Traced shift = builder.sub(penalised(builder, cosines), cosines);
                        const Graph::Traced scaled = builder.scale(
                            builder.add(cosines, builder.mul(targets, shift)), scale_);

                        return builder.scale(
                            builder.mul(targets, builder.log_softmax(scaled)), -1.0);
                    }

                    [[nodiscard]] bool averages_classes() const noexcept final { return false; }

                private:
                    /** @brief Emits the cosine a row's own class takes instead of @p cosines. */
                    [[nodiscard]] virtual Graph::Traced penalised(
                        const Graph::GraphBuilder& builder,
                        const Graph::Traced& cosines) const noexcept = 0;

                    double scale_ = 1.0;
            };

            /** @brief cos - m. */
            class AdditiveMarginTerms final : public MarginTerms
            {
                public:
                    AdditiveMarginTerms(double scale, double margin) noexcept
                        : MarginTerms(scale), margin_(margin)
                    {

                    }

                private:
                    [[nodiscard]] Graph::Traced penalised(
                        const Graph::GraphBuilder& builder,
                        const Graph::Traced& cosines) const noexcept override
                    {
                        return builder.sub(cosines, builder.constant_like(cosines, margin_));
                    }

                    double margin_ = 0.0;
            };

            /** @brief cos(theta + m), made monotonic past theta = pi - m. */
            class AngularMarginTerms final : public MarginTerms
            {
                public:
                    AngularMarginTerms(double scale, double margin) noexcept
                        : MarginTerms(scale), margin_(margin)
                    {

                    }

                private:
                    [[nodiscard]] Graph::Traced penalised(
                        const Graph::GraphBuilder& builder,
                        const Graph::Traced& cosines) const noexcept override
                    {
                        const Graph::Traced squared_sine = builder.sub(
                            builder.constant_like(cosines, 1.0), builder.mul(cosines, cosines));
                        const Graph::Traced sine = builder.sqrt(builder.maximum(
                            squared_sine,
                            builder.constant_like(cosines, K_SMALLEST_SQUARED_SINE)));
                        const Graph::Traced widened =
                            builder.sub(builder.scale(cosines, std::cos(margin_)),
                                        builder.scale(sine, std::sin(margin_)));

                        // Past theta + m = pi the cosine would rise again, so it falls linearly.
                        const Graph::Traced fallback = builder.sub(
                            cosines,
                            builder.constant_like(cosines, margin_ * std::sin(margin_)));
                        const Graph::Traced past = builder.less_equal(
                            cosines, builder.constant_like(cosines, -std::cos(margin_)));

                        return builder.select(past, fallback, widened);
                    }

                    double margin_ = 0.0;
            };

            /** @brief Allocates one Terms of @p scale and @p margin behind the interface. */
            template <typename Terms>
            [[nodiscard]] Result<std::unique_ptr<const ClassTerms>> make_margin(
                double scale, double margin) noexcept
            {
                return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
                {
                    return std::unique_ptr<const ClassTerms>(
                        std::make_unique<Terms>(scale, margin));
                });
            }
        } // namespace

        Result<std::unique_ptr<const ClassTerms>> make_additive_margin_terms(double scale,
                                                                             double margin) noexcept
        {
            SA_FAIL_IF(!(std::isfinite(scale) && scale > 0.0) || !(margin >= 0.0 && margin < 2.0),
                       StatusCode::InvalidDescription,
                       "A CosFace loss takes a scale above 0 and a margin in [0, 2); got {} and {}",
                       scale, margin);

            return make_margin<AdditiveMarginTerms>(scale, margin);
        }

        Result<std::unique_ptr<const ClassTerms>> make_angular_margin_terms(double scale,
                                                                            double margin) noexcept
        {
            SA_FAIL_IF(!(std::isfinite(scale) && scale > 0.0)
                           || !(margin >= 0.0 && margin < K_HALF_PI),
                       StatusCode::InvalidDescription,
                       "An ArcFace loss takes a scale above 0 and a margin in [0, pi / 2); got {} "
                       "and {}",
                       scale, margin);

            return make_margin<AngularMarginTerms>(scale, margin);
        }

    } // namespace Train
} // namespace SushiAI
