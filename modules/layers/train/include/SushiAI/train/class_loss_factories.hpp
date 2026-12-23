/**************************************************************************/
/* class_loss_factories.hpp                                               */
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
 * @file class_loss_factories.hpp
 * @brief Declares the factories of the classification objectives a training file names.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string_view>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/objective_context.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names the soft-target binary cross entropy in an objective section. */
        inline constexpr std::string_view K_SOFT_BCE_TYPE = "soft_bce";

        /** @brief Names the focal loss in an objective section. */
        inline constexpr std::string_view K_FOCAL_TYPE = "focal";

        /** @brief Names the varifocal loss in an objective section. */
        inline constexpr std::string_view K_VARIFOCAL_TYPE = "varifocal";

        /** @brief Names the logit-adjusted cross entropy in an objective section. */
        inline constexpr std::string_view K_LOGIT_ADJUSTED_TYPE = "logit_adjusted_ce";

        /** @brief Names the symmetric cross entropy in an objective section. */
        inline constexpr std::string_view K_SYMMETRIC_CE_TYPE = "symmetric_ce";

        /** @brief Names the generalised cross entropy in an objective section. */
        inline constexpr std::string_view K_GENERALIZED_CE_TYPE = "generalized_ce";

        /** @brief Names the cosine margin loss in an objective section. */
        inline constexpr std::string_view K_COSINE_MARGIN_TYPE = "cosine_margin";

        /**
         * @brief Builds sigmoid cross entropy against single-label or soft targets.
         *
         * Reads "class_weights" and the selection keys.
         */
        [[nodiscard]] Result<std::unique_ptr<Objective>> make_soft_bce(
            const ObjectiveContext& given, const Config::Value& attributes,
            std::string_view context) noexcept;

        /**
         * @brief Builds a focal loss.
         *
         * Reads "mode" ("multiclass", softmax, the default; or "multilabel", sigmoid), "gamma"
         * (2), "alpha" (0.25, multilabel only), "class_weights" and the selection keys.
         */
        [[nodiscard]] Result<std::unique_ptr<Objective>> make_focal(
            const ObjectiveContext& given, const Config::Value& attributes,
            std::string_view context) noexcept;

        /**
         * @brief Builds a varifocal loss over `quality_targets`.
         *
         * Reads "alpha" (0.75), "gamma" (2), "class_weights" and the selection keys.
         */
        [[nodiscard]] Result<std::unique_ptr<Objective>> make_varifocal(
            const ObjectiveContext& given, const Config::Value& attributes,
            std::string_view context) noexcept;

        /**
         * @brief Builds cross entropy over logits shifted by tau times the log class priors.
         *
         * Reads "class_counts" (the samples of each class in the training split, each above 0),
         * "tau" (1), "class_weights" and the selection keys.
         */
        [[nodiscard]] Result<std::unique_ptr<Objective>> make_logit_adjusted_ce(
            const ObjectiveContext& given, const Config::Value& attributes,
            std::string_view context) noexcept;

        /**
         * @brief Builds a symmetric cross entropy.
         *
         * Reads "alpha" (0.1), "beta" (1), "log_zero" (-4), "class_weights" and the selection
         * keys.
         */
        [[nodiscard]] Result<std::unique_ptr<Objective>> make_symmetric_ce(
            const ObjectiveContext& given, const Config::Value& attributes,
            std::string_view context) noexcept;

        /**
         * @brief Builds a generalised cross entropy.
         *
         * Reads "q" (0.7), "class_weights" and the selection keys.
         */
        [[nodiscard]] Result<std::unique_ptr<Objective>> make_generalized_ce(
            const ObjectiveContext& given, const Config::Value& attributes,
            std::string_view context) noexcept;

        /**
         * @brief Builds a margin loss over the cosines of a `cosine_linear` head.
         *
         * Reads "margin_type" ("arcface", the default, or "cosface"), "margin" (0.5 or 0.35),
         * "scale" (64 or 30), "class_weights" and the selection keys.
         */
        [[nodiscard]] Result<std::unique_ptr<Objective>> make_cosine_margin(
            const ObjectiveContext& given, const Config::Value& attributes,
            std::string_view context) noexcept;

    } // namespace Train
} // namespace SushiAI
