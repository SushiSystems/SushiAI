/**************************************************************************/
/* free_class_loss_choice.cpp                                             */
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
 * @file free_class_loss_choice.cpp
 * @brief Implements the class losses of the anchor-free objective and their reader.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#include <SushiAI/vision/training/free_class_loss_choice.hpp>

#include <cmath>
#include <iterator>
#include <string>
#include <utility>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/class_terms.hpp>
#include <SushiAI/train/dense_losses.hpp>

namespace SushiAI::Vision::Training
{
    namespace
    {
        using Graph::Traced;
        using Graph::ValueID;

        /** @brief Holds the name a refusal gives the class loss member. */
        constexpr std::string_view K_SECTION = "objective.class_loss";

        /** @brief Holds the keys of the member. */
        constexpr std::string_view K_TYPE_KEY = "type";
        constexpr std::string_view K_ALPHA_KEY = "alpha";
        constexpr std::string_view K_GAMMA_KEY = "gamma";

        /** @brief Holds the names "type" accepts. */
        constexpr std::string_view K_BCE_TYPE = "bce";
        constexpr std::string_view K_VARIFOCAL_TYPE = "varifocal";
        constexpr std::string_view K_MATCHABILITY_TYPE = "mal";

        /** @brief Holds the alpha and gamma of varifocal loss in Zhang et al. (CVPR 2021). */
        constexpr double K_VARIFOCAL_ALPHA = 0.75;
        constexpr double K_VARIFOCAL_GAMMA = 2.0;

        /** @brief Holds the gamma DEIM's configuration uses. */
        constexpr double K_MATCHABILITY_GAMMA = 1.5;

        /** @brief Keeps a positive of IoU 0 a positive, and the base of a power above 0. */
        constexpr double K_SMALLEST_QUALITY = 1e-7;

        /** @brief Returns `[B, H, W, C]` targets: the IoU in each positive's class, else 0. */
        [[nodiscard]] Traced quality_targets(const Graph::GraphBuilder& builder,
                                             ValueID target_scores, ValueID quality) noexcept
        {
            const Traced zero = builder.constant_like(target_scores, 0.0);
            const Traced absent = builder.less_equal(target_scores, zero);
            const Traced present = builder.select(
                absent, zero, builder.constant_like(target_scores, 1.0));
            const Traced floored = builder.maximum(
                quality, builder.constant_like(quality, K_SMALLEST_QUALITY));

            return builder.broadcast_mul(present, floored, Graph::BroadcastSide::Leading);
        }

        /** @brief Cross entropy against the task-aligned scores, softplus(x) - x t. */
        class AssignedClassLoss final : public FreeClassLoss
        {
            public:
                [[nodiscard]] bool reads_quality() const noexcept override { return false; }

                [[nodiscard]] Traced emit(const Graph::GraphBuilder& builder,
                                          const Graph::Graph&, ValueID logits,
                                          ValueID target_scores,
                                          ValueID) const noexcept override
                {
                    return builder.sub(builder.softplus(logits),
                                       builder.mul(logits, target_scores));
                }

                [[nodiscard]] Traced emit_sum(const Graph::GraphBuilder& builder,
                                              const Graph::Graph&, ValueID logits,
                                              ValueID target_scores, ValueID,
                                              ValueID weights) const noexcept override
                {
                    return builder.logistic_loss(logits, target_scores, weights);
                }
        };

        /** @brief Varifocal terms over the quality targets. */
        class VarifocalClassLoss final : public FreeClassLoss
        {
            public:
                explicit VarifocalClassLoss(std::unique_ptr<const Train::ClassTerms> terms) noexcept
                    : terms_(std::move(terms))
                {

                }

                [[nodiscard]] bool reads_quality() const noexcept override { return true; }

                [[nodiscard]] Traced emit(const Graph::GraphBuilder& builder,
                                          const Graph::Graph& graph, ValueID logits,
                                          ValueID target_scores,
                                          ValueID quality) const noexcept override
                {
                    SA_TRY_ASSIGN(const ValueID targets,
                                  quality_targets(builder, target_scores, quality));
                    return terms_->emit(builder, graph, logits, targets);
                }

            private:
                /// @brief Holds the varifocal terms.
                std::unique_ptr<const Train::ClassTerms> terms_;
        };

        /** @brief Matchability-aware terms: target q^gamma, negatives weighted by p^gamma. */
        class MatchabilityClassLoss final : public FreeClassLoss
        {
            public:
                explicit MatchabilityClassLoss(double gamma) noexcept : gamma_(gamma)
                {

                }

                [[nodiscard]] bool reads_quality() const noexcept override { return true; }

                [[nodiscard]] Traced emit(const Graph::GraphBuilder& builder,
                                          const Graph::Graph& graph, ValueID logits,
                                          ValueID target_scores,
                                          ValueID quality) const noexcept override
                {
                    SA_TRY_ASSIGN(const ValueID matched,
                                  quality_targets(builder, target_scores, quality));
                    const Traced zero = builder.constant_like(matched, 0.0);
                    const Traced floor = builder.constant_like(matched, K_SMALLEST_QUALITY);
                    const Traced negative = builder.less_equal(matched, zero);
                    SA_TRY_ASSIGN(const ValueID targets,
                                  builder.select(negative, zero,
                                                 builder.pow(builder.maximum(matched, floor),
                                                             gamma_)));
                    // DEIM weighs a negative by its score with no gradient through the weight.
                    const Traced p = builder.stop_gradient(builder.sigmoid(logits));
                    const Traced weight = builder.select(
                        negative, builder.pow(builder.maximum(p, floor), gamma_),
                        builder.constant_like(matched, 1.0));

                    return builder.mul(weight, Train::emit_logistic_terms(builder, graph, logits,
                                                                          targets));
                }

            private:
                /// @brief Holds the exponent of the quality and of a negative's score.
                double gamma_ = 0.0;
        };

        /** @brief Allocates one Loss from @p arguments behind the interface. */
        template <typename Loss, typename... Arguments>
        [[nodiscard]] Result<std::shared_ptr<const FreeClassLoss>> allocate(
            Arguments&&... arguments) noexcept
        {
            return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                return std::shared_ptr<const FreeClassLoss>(
                    std::make_shared<Loss>(std::forward<Arguments>(arguments)...));
            });
        }

        /** @brief Checks that @p value, read from @p key, is finite and at least 0. */
        [[nodiscard]] Status check_nonnegative(const Config::SectionReader& reader,
                                               std::string_view key, double value) noexcept
        {
            SA_FAIL_IF(!std::isfinite(value) || value < 0.0, StatusCode::InvalidDescription,
                       "{} must be at least 0; got {}", reader.member(key), value);
            return Status();
        }
    } // namespace

    Result<std::shared_ptr<const FreeClassLoss>> make_assigned_class_loss() noexcept
    {
        return allocate<AssignedClassLoss>();
    }

    Result<std::shared_ptr<const FreeClassLoss>> read_free_class_loss(
        const Config::Value& section) noexcept
    {
        const Config::SectionReader outer(section, "objective");
        if (!outer.has(K_FREE_CLASS_LOSS_KEY))
            return make_assigned_class_loss();

        SA_TRY_ASSIGN(const Config::Value* const member, outer.find(K_FREE_CLASS_LOSS_KEY));
        const Config::SectionReader reader(*member, K_SECTION);
        SA_TRY(reader.check_object());
        SA_TRY_ASSIGN(const Config::Value* const type,
                      reader.find_of(K_TYPE_KEY, Config::Kind::String));
        SA_TRY_ASSIGN(const std::string* const name,
                      Config::read_string(*type, reader.member(K_TYPE_KEY)));

        if (*name == K_BCE_TYPE)
        {
            const std::string_view keys[] = {K_TYPE_KEY};
            SA_TRY(reader.check_keys(Config::KeySpan(keys, std::size(keys))));
            return make_assigned_class_loss();
        }

        if (*name == K_VARIFOCAL_TYPE)
        {
            const std::string_view keys[] = {K_TYPE_KEY, K_ALPHA_KEY, K_GAMMA_KEY};
            SA_TRY(reader.check_keys(Config::KeySpan(keys, std::size(keys))));
            double alpha = K_VARIFOCAL_ALPHA;
            double gamma = K_VARIFOCAL_GAMMA;
            SA_TRY(reader.read_optional(K_ALPHA_KEY, alpha));
            SA_TRY(reader.read_optional(K_GAMMA_KEY, gamma));
            SA_TRY_ASSIGN(std::unique_ptr<const Train::ClassTerms> terms,
                          Train::make_varifocal_terms(alpha, gamma));
            return allocate<VarifocalClassLoss>(std::move(terms));
        }

        SA_FAIL_IF(*name != K_MATCHABILITY_TYPE, StatusCode::InvalidDescription,
                   "{} is '{}'; a class loss is '{}', '{}' or '{}'", reader.member(K_TYPE_KEY),
                   *name, K_BCE_TYPE, K_VARIFOCAL_TYPE, K_MATCHABILITY_TYPE);
        const std::string_view keys[] = {K_TYPE_KEY, K_GAMMA_KEY};
        SA_TRY(reader.check_keys(Config::KeySpan(keys, std::size(keys))));
        double gamma = K_MATCHABILITY_GAMMA;
        SA_TRY(reader.read_optional(K_GAMMA_KEY, gamma));
        SA_TRY(check_nonnegative(reader, K_GAMMA_KEY, gamma));
        return allocate<MatchabilityClassLoss>(gamma);
    }

} // namespace SushiAI::Vision::Training
