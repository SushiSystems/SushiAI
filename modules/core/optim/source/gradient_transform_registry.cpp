/**************************************************************************/
/* gradient_transform_registry.cpp                                        */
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
 * @file gradient_transform_registry.cpp
 * @brief Implements the lookup of a gradient transform and the reader of an optimizer's two keys.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/gradient_transform_registry.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/config/registry.hpp>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/optimizer.hpp>

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Names the key of an entry that states which transform it describes. */
            constexpr std::string_view K_TYPE_KEY = "type";

            /**
             * @brief Adds the transform one entry of the list describes to @p optimizer.
             * @param where What to call the entry in a diagnostic.
             * @return Success, or InvalidDescription for an entry with no "type", for what the
             *         factory refuses and for what Optimizer::add_gradient_transform refuses.
             */
            [[nodiscard]] Status add_entry(ExecutionBackend& backend, Optimizer& optimizer,
                                           const Config::Value& entry, const std::string& where)
            {
                SA_TRY_ASSIGN(const Config::Value& stated, entry.at(K_TYPE_KEY, where));
                SA_TRY_ASSIGN(const std::string& type,
                              stated.as_string(Config::member_of(where, K_TYPE_KEY)));

                const std::vector<ParameterSlot>& slots = optimizer.parameters();
                SA_TRY_ASSIGN(std::unique_ptr<GradientTransform> transform,
                              make_gradient_transform(
                                  backend.engine(), type,
                                  SushiRuntime::span<const ParameterSlot>(slots.data(),
                                                                          slots.size()),
                                  entry.without(K_TYPE_KEY), where));

                return SA_ANNOTATE(optimizer.add_gradient_transform(std::move(transform)), "{}",
                                   where);
            }
        } // namespace

        Result<std::unique_ptr<GradientTransform>> make_gradient_transform(
            SushiBLAS::Engine& engine, std::string_view type,
            SushiRuntime::span<const ParameterSlot> slots, const Config::Value& attributes,
            std::string_view context) noexcept
        {
            const Result<const GradientTransformEntry&> entry = Config::find_entry(
                K_GRADIENT_TRANSFORM_REGISTRY, type, "gradient transform type");
            SA_TRY(SA_ANNOTATE(entry.status(), "{}", context));

            return entry.value().make(engine, slots, attributes, context);
        }

        Status apply_gradient_keys(ExecutionBackend& backend, Optimizer& optimizer,
                                   const Config::Value& attributes,
                                   std::string_view context) noexcept
        {
            if (attributes.has(K_GRADIENT_TRANSFORMS_KEY))
            {
                const std::string where = Config::member_of(context, K_GRADIENT_TRANSFORMS_KEY);
                SA_TRY_ASSIGN(const Config::Value& list,
                              attributes.at(K_GRADIENT_TRANSFORMS_KEY, where));
                SA_TRY_ASSIGN(const std::vector<Config::Value>& entries, list.as_array(where));

                for (std::size_t index = 0; index < entries.size(); ++index)
                {
                    SA_TRY(add_entry(backend, optimizer, entries[index],
                                     Config::entry_of(where, index)));
                }
            }

            if (!attributes.has(K_CLIP_NORM_KEY))
                return Status();

            const std::string where = Config::member_of(context, K_CLIP_NORM_KEY);
            SA_TRY_ASSIGN(const Config::Value& stated, attributes.at(K_CLIP_NORM_KEY, where));
            SA_TRY_ASSIGN(const double max_norm, stated.as_real(where));
            return SA_ANNOTATE(optimizer.enable_gradient_clip(max_norm), "{}", where);
        }
    } // namespace Optim
} // namespace SushiAI
