/**************************************************************************/
/* gradient_transform_registry.hpp                                        */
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
 * @file gradient_transform_registry.hpp
 * @brief Declares the gradient transforms a training file may name and the reader of their keys.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <memory>
#include <string_view>

#include <SushiBLAS/engine/engine.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/adaptive_gradient_clip.hpp>
#include <SushiAI/optim/clip_by_block_rms.hpp>
#include <SushiAI/optim/clip_by_global_norm.hpp>
#include <SushiAI/optim/clip_by_value.hpp>
#include <SushiAI/optim/gradient_centralization.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/optim/zero_non_finite.hpp>

namespace SushiAI
{
    class ExecutionBackend;

    namespace Optim
    {
        class Optimizer;

        /** @brief Names the key of an optimizer that lists its gradient transforms. */
        inline constexpr std::string_view K_GRADIENT_TRANSFORMS_KEY = "gradient_transforms";

        /** @brief Names the key of an optimizer that clips the gradients to a global norm. */
        inline constexpr std::string_view K_CLIP_NORM_KEY = "clip_norm";

        /**
         * @brief Builds one transform over @p slots from an entry of the list.
         * @param attributes The entry without its "type"; the factory refuses a key it does
         *                   not know.
         * @param context What to call the entry in a diagnostic.
         */
        using GradientTransformFactory = Result<std::unique_ptr<GradientTransform>> (*)(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
            const Config::Value& attributes, std::string_view context);

        /** @brief One row of @ref K_GRADIENT_TRANSFORM_REGISTRY. */
        struct GradientTransformEntry
        {
            /** @brief The "type" an entry of the list spells. */
            std::string_view type;

            /** @brief What builds it. */
            GradientTransformFactory make;
        };

        /** @brief Lists the transforms an entry of 'gradient_transforms' may name, by type. */
        inline constexpr std::array<GradientTransformEntry, 6> K_GRADIENT_TRANSFORM_REGISTRY = {{
            {K_ADAPTIVE_GRADIENT_CLIP_TYPE, &make_adaptive_gradient_clip},
            {K_GRADIENT_CENTRALIZATION_TYPE, &make_gradient_centralization},
            {K_CLIP_BY_BLOCK_RMS_TYPE, &make_clip_by_block_rms},
            {K_CLIP_BY_GLOBAL_NORM_TYPE, &make_clip_by_global_norm},
            {K_CLIP_BY_VALUE_TYPE, &make_clip_by_value},
            {K_ZERO_NON_FINITE_TYPE, &make_zero_non_finite},
        }};

        /**
         * @brief Builds the transform @p type names over @p slots.
         * @return The transform, never null, or InvalidDescription for a type no row holds and
         *         for what the factory of the type refuses.
         */
        [[nodiscard]] Result<std::unique_ptr<GradientTransform>> make_gradient_transform(
            SushiBLAS::Engine& engine, std::string_view type,
            SushiRuntime::span<const ParameterSlot> slots, const Config::Value& attributes,
            std::string_view context) noexcept;

        /**
         * @brief Adds the transforms 'gradient_transforms' lists to @p optimizer, in the order
         *        of the list, then enables the clip 'clip_norm' states.
         * @param backend The backend @p optimizer was made over.
         * @param context What to call the optimizer in a diagnostic.
         * @return Success, also when neither key is stated, or InvalidDescription naming the
         *         entry or the key that was refused.
         */
        [[nodiscard]] Status apply_gradient_keys(ExecutionBackend& backend, Optimizer& optimizer,
                                                 const Config::Value& attributes,
                                                 std::string_view context) noexcept;
    } // namespace Optim
} // namespace SushiAI
