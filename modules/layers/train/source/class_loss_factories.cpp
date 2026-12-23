/**************************************************************************/
/* class_loss_factories.cpp                                               */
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
 * @file class_loss_factories.cpp
 * @brief Implements the factories of the classification objectives a training file names.
 * @author Mustafa Garip
 */

#include <SushiAI/train/class_loss_factories.hpp>

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/train/class_loss_objective.hpp>
#include <SushiAI/train/margin_terms.hpp>
#include <SushiAI/train/objective_output.hpp>
#include <SushiAI/train/single_label_targets.hpp>

#include "dense_objective.hpp"

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Holds what every factory reads before its own keys. */
            struct ClassSection
            {
                ObjectiveSelection selection; /**< The output read and the rows kept. */
                std::int64_t batch = 0;       /**< N. */
                std::int64_t classes = 0;     /**< C, the width of the output. */
                ClassVector class_weights;    /**< Absent unless stated. */
            };

            /** @brief Reads the selection, the extents and the class weights of a section. */
            [[nodiscard]] Result<ClassSection> read_section(
                const ObjectiveContext& given, const Config::Value& attributes,
                std::string_view context, SushiRuntime::span<const std::string_view> own) noexcept
            {
                ClassSection section;
                SA_TRY_ASSIGN(section.selection,
                              read_selection_with_keys(attributes, context, own));
                SA_TRY_ASSIGN(const OutputShape* const port,
                              Detail::read_matrix_output(given, context, section.selection.output));
                section.batch = port->shape[0];
                section.classes = port->shape[1];
                SA_TRY_ASSIGN(section.class_weights,
                              read_class_weights(attributes, section.classes, context));

                return section;
            }

            /** @brief Returns @p key of @p attributes as a number, or @p fallback without it. */
            [[nodiscard]] Result<double> read_number(const Config::Value& attributes,
                                                     std::string_view key, double fallback,
                                                     std::string_view context) noexcept
            {
                double value = fallback;
                SA_TRY(Config::SectionReader(attributes, context).read_optional(key, value));
                return value;
            }

            /** @brief Assembles the objective of @p section from @p terms and @p targets. */
            [[nodiscard]] Result<std::unique_ptr<Objective>> assemble(
                std::string_view type, ClassSection section,
                Result<std::unique_ptr<const ClassTerms>> terms,
                Result<std::unique_ptr<const ClassTargets>> targets,
                ClassVector logit_offsets = ClassVector()) noexcept
            {
                ClassLossParts parts;
                SA_TRY_ASSIGN(parts.terms, std::move(terms));
                SA_TRY_ASSIGN(parts.targets, std::move(targets));
                parts.class_weights = std::move(section.class_weights);
                parts.logit_offsets = std::move(logit_offsets);

                SA_TRY_ASSIGN(std::unique_ptr<ClassLossObjective> made,
                              ClassLossObjective::make(type, section.batch, section.classes,
                                                       std::move(parts),
                                                       std::move(section.selection)));
                return std::unique_ptr<Objective>(std::move(made));
            }
        } // namespace

        Result<std::unique_ptr<Objective>> make_soft_bce(const ObjectiveContext& given,
                                                         const Config::Value& attributes,
                                                         std::string_view context) noexcept
        {
            static constexpr std::string_view K_KEYS[] = {K_CLASS_WEIGHTS_KEY};
            SA_TRY_ASSIGN(ClassSection section,
                          read_section(given, attributes, context, K_KEYS));

            return assemble(K_SOFT_BCE_TYPE, std::move(section), make_logistic_terms(),
                            make_single_label_targets());
        }

        Result<std::unique_ptr<Objective>> make_focal(const ObjectiveContext& given,
                                                      const Config::Value& attributes,
                                                      std::string_view context) noexcept
        {
            static constexpr std::string_view K_KEYS[] = {K_CLASS_WEIGHTS_KEY, "mode", "gamma",
                                                          "alpha"};
            SA_TRY_ASSIGN(ClassSection section,
                          read_section(given, attributes, context, K_KEYS));
            SA_TRY_ASSIGN(const double gamma, read_number(attributes, "gamma", 2.0, context));

            bool is_multilabel = false;
            if (attributes.has("mode"))
            {
                SA_TRY_ASSIGN(const Config::Value& stated, attributes.at("mode", context));
                SA_TRY_ASSIGN(const std::string& mode, stated.as_string(context));
                SA_FAIL_IF(mode != "multiclass" && mode != "multilabel",
                           StatusCode::InvalidDescription,
                           "{}: 'mode' is 'multiclass' or 'multilabel'; got '{}'", context, mode);
                is_multilabel = mode == "multilabel";
            }

            if (!is_multilabel)
            {
                SA_FAIL_IF(attributes.has("alpha"), StatusCode::InvalidDescription,
                           "{}: 'alpha' belongs to the multilabel mode; a multiclass focal loss "
                           "balances its classes with '{}'",
                           context, K_CLASS_WEIGHTS_KEY);

                return assemble(K_FOCAL_TYPE, std::move(section),
                                make_softmax_focal_terms(gamma), make_single_label_targets());
            }

            SA_TRY_ASSIGN(const double alpha, read_number(attributes, "alpha", 0.25, context));

            return assemble(K_FOCAL_TYPE, std::move(section),
                            make_sigmoid_focal_terms(gamma, alpha), make_multi_label_targets());
        }

        Result<std::unique_ptr<Objective>> make_varifocal(const ObjectiveContext& given,
                                                          const Config::Value& attributes,
                                                          std::string_view context) noexcept
        {
            static constexpr std::string_view K_KEYS[] = {K_CLASS_WEIGHTS_KEY, "alpha", "gamma"};
            SA_TRY_ASSIGN(ClassSection section,
                          read_section(given, attributes, context, K_KEYS));
            SA_TRY_ASSIGN(const double alpha, read_number(attributes, "alpha", 0.75, context));
            SA_TRY_ASSIGN(const double gamma, read_number(attributes, "gamma", 2.0, context));

            return assemble(K_VARIFOCAL_TYPE, std::move(section),
                            make_varifocal_terms(alpha, gamma), make_quality_targets());
        }

        Result<std::unique_ptr<Objective>> make_logit_adjusted_ce(
            const ObjectiveContext& given, const Config::Value& attributes,
            std::string_view context) noexcept
        {
            static constexpr std::string_view K_KEYS[] = {K_CLASS_WEIGHTS_KEY, "class_counts",
                                                          "tau"};
            SA_TRY_ASSIGN(ClassSection section,
                          read_section(given, attributes, context, K_KEYS));
            SA_TRY_ASSIGN(const double tau, read_number(attributes, "tau", 1.0, context));
            SA_FAIL_IF(!attributes.has("class_counts"), StatusCode::InvalidDescription,
                       "{} needs 'class_counts', the samples of each class of the training split "
                       "that `sushiai audit` counts",
                       context);
            SA_TRY_ASSIGN(std::vector<double> offsets,
                          read_class_values(attributes, "class_counts", section.classes,
                                            context));

            double total = 0.0;
            for (const double count : offsets)
            {
                SA_FAIL_IF(count <= 0.0, StatusCode::InvalidDescription,
                           "{}: 'class_counts' holds {}; every class needs a count above 0",
                           context, count);
                total += count;
            }
            for (double& value : offsets)
                value = tau * std::log(value / total);

            SA_TRY_ASSIGN(ClassVector shift, ClassVector::make(std::move(offsets)));

            return assemble(K_LOGIT_ADJUSTED_TYPE, std::move(section), make_cross_entropy_terms(),
                            make_single_label_targets(), std::move(shift));
        }

        Result<std::unique_ptr<Objective>> make_symmetric_ce(const ObjectiveContext& given,
                                                             const Config::Value& attributes,
                                                             std::string_view context) noexcept
        {
            static constexpr std::string_view K_KEYS[] = {K_CLASS_WEIGHTS_KEY, "alpha", "beta",
                                                          "log_zero"};
            SA_TRY_ASSIGN(ClassSection section,
                          read_section(given, attributes, context, K_KEYS));
            SA_TRY_ASSIGN(const double alpha, read_number(attributes, "alpha", 0.1, context));
            SA_TRY_ASSIGN(const double beta, read_number(attributes, "beta", 1.0, context));
            SA_TRY_ASSIGN(const double log_zero,
                          read_number(attributes, "log_zero", -4.0, context));

            return assemble(K_SYMMETRIC_CE_TYPE, std::move(section),
                            make_symmetric_cross_entropy_terms(alpha, beta, log_zero),
                            make_single_label_targets());
        }

        Result<std::unique_ptr<Objective>> make_generalized_ce(const ObjectiveContext& given,
                                                               const Config::Value& attributes,
                                                               std::string_view context) noexcept
        {
            static constexpr std::string_view K_KEYS[] = {K_CLASS_WEIGHTS_KEY, "q"};
            SA_TRY_ASSIGN(ClassSection section,
                          read_section(given, attributes, context, K_KEYS));
            SA_TRY_ASSIGN(const double q, read_number(attributes, "q", 0.7, context));

            return assemble(K_GENERALIZED_CE_TYPE, std::move(section),
                            make_generalized_cross_entropy_terms(q), make_single_label_targets());
        }

        Result<std::unique_ptr<Objective>> make_cosine_margin(const ObjectiveContext& given,
                                                              const Config::Value& attributes,
                                                              std::string_view context) noexcept
        {
            static constexpr std::string_view K_KEYS[] = {K_CLASS_WEIGHTS_KEY, "margin_type",
                                                          "margin", "scale"};
            SA_TRY_ASSIGN(ClassSection section,
                          read_section(given, attributes, context, K_KEYS));

            bool is_additive = false;
            if (attributes.has("margin_type"))
            {
                SA_TRY_ASSIGN(const Config::Value& stated, attributes.at("margin_type", context));
                SA_TRY_ASSIGN(const std::string& kind, stated.as_string(context));
                SA_FAIL_IF(kind != "arcface" && kind != "cosface", StatusCode::InvalidDescription,
                           "{}: 'margin_type' is 'arcface' or 'cosface'; got '{}'", context, kind);
                is_additive = kind == "cosface";
            }

            SA_TRY_ASSIGN(const double margin,
                          read_number(attributes, "margin", is_additive ? 0.35 : 0.5, context));
            SA_TRY_ASSIGN(const double scale,
                          read_number(attributes, "scale", is_additive ? 30.0 : 64.0, context));

            return assemble(K_COSINE_MARGIN_TYPE, std::move(section),
                            is_additive ? make_additive_margin_terms(scale, margin)
                                        : make_angular_margin_terms(scale, margin),
                            make_single_label_targets());
        }

    } // namespace Train
} // namespace SushiAI
