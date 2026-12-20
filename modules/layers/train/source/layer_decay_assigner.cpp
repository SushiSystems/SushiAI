/**************************************************************************/
/* layer_decay_assigner.cpp                                               */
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
 * @file layer_decay_assigner.cpp
 * @brief Implements the assigner that lowers the learning rate of a block by its depth.
 * @author Mustafa Garip
 */

#include <SushiAI/train/layer_decay_assigner.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <utility>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/optim/name_pattern.hpp>
#include <SushiAI/seam/seam.hpp>

#include "group_section.hpp"

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Names the member that states the factor of one block of depth. */
            constexpr std::string_view K_DECAY_KEY = "decay";

            /** @brief Names the member that states what a name carries before its block index. */
            constexpr std::string_view K_PREFIX_KEY = "prefix";

            /** @brief Names the member that states the number of blocks. */
            constexpr std::string_view K_LAYERS_KEY = "layers";

            /** @brief Names the member that lists the patterns of the stem. */
            constexpr std::string_view K_STEM_KEY = "stem";

            /** @brief Lists the keys a 'parameter_groups' object of this type may carry. */
            constexpr std::string_view K_KEYS[] = {
                Detail::K_GROUPS_TYPE_KEY, K_DECAY_KEY, K_PREFIX_KEY, K_LAYERS_KEY, K_STEM_KEY,
            };

            /** @brief Holds the most digits a block index may have, which keeps it in 32 bits. */
            constexpr std::size_t K_MAX_INDEX_DIGITS = 9;

            /** @brief Reads the members of @p section; an allocation throw escapes. */
            [[nodiscard]] Result<LayerDecayOptions> read_options(const Config::Value& section,
                                                                 std::string_view context)
            {
                const Config::SectionReader reader(section, context);
                SA_TRY(reader.check_object());
                SA_TRY(reader.check_keys(Config::KeySpan(K_KEYS, std::size(K_KEYS))));

                LayerDecayOptions options;
                SA_TRY_ASSIGN(const Config::Value* const decay, reader.find(K_DECAY_KEY));
                SA_TRY_ASSIGN(options.decay,
                              Config::read_real(*decay, reader.member(K_DECAY_KEY)));

                if (reader.has(K_PREFIX_KEY))
                {
                    SA_TRY_ASSIGN(const Config::Value* const member, reader.find(K_PREFIX_KEY));
                    SA_TRY_ASSIGN(const std::string* const prefix,
                                  Config::read_string(*member, reader.member(K_PREFIX_KEY)));
                    options.prefix = *prefix;
                }

                if (reader.has(K_LAYERS_KEY))
                {
                    const std::string where = reader.member(K_LAYERS_KEY);
                    SA_TRY_ASSIGN(const Config::Value* const member, reader.find(K_LAYERS_KEY));
                    SA_TRY_ASSIGN(const std::int64_t layers, Config::read_whole(*member, where));
                    SA_FAIL_IF(layers <= 0, StatusCode::InvalidDescription,
                               "{} must be positive, but it is {}", where, layers);
                    options.layers = static_cast<std::size_t>(layers);
                }

                SA_TRY_ASSIGN(options.stem, Detail::read_patterns(reader, K_STEM_KEY));
                return options;
            }

            /** @brief Returns the largest block index a name of @p bindings states, if any does. */
            [[nodiscard]] std::optional<std::size_t> largest_block(
                SushiRuntime::span<const ParameterBinding> bindings, std::string_view prefix)
            {
                std::optional<std::size_t> largest;
                for (const ParameterBinding& binding : bindings)
                {
                    const std::optional<std::size_t> block = block_index_of(binding.name, prefix);
                    if (block.has_value())
                        largest = std::max(largest.value_or(0), *block);
                }

                return largest;
            }
        } // namespace

        Status check_layer_decay_options(const LayerDecayOptions& options) noexcept
        {
            // The comparisons are false for a NaN, which is refused with the values outside.
            SA_FAIL_IF(!(options.decay > 0.0) || !(options.decay <= 1.0),
                       StatusCode::InvalidDescription,
                       "A layer decay of {} is outside (0, 1]", options.decay);
            SA_FAIL_IF(options.prefix.empty(), StatusCode::InvalidDescription,
                       "A layer decay has an empty prefix; the prefix is what a parameter name "
                       "carries before the index of its block");

            for (const std::string& pattern : options.stem)
                SA_TRY(Optim::check_name_pattern(pattern, "A stem pattern of a layer decay"));

            return Status();
        }

        std::optional<std::size_t> block_index_of(std::string_view name,
                                                  std::string_view prefix) noexcept
        {
            if (name.size() <= prefix.size() || name.substr(0, prefix.size()) != prefix)
                return std::nullopt;

            std::size_t index = 0;
            std::size_t digits = 0;
            std::size_t at = prefix.size();
            while (at < name.size() && name[at] >= '0' && name[at] <= '9'
                   && digits <= K_MAX_INDEX_DIGITS)
            {
                index = index * 10 + static_cast<std::size_t>(name[at] - '0');
                ++digits;
                ++at;
            }

            const bool ends = at == name.size() || name[at] == '.';
            if (digits == 0 || digits > K_MAX_INDEX_DIGITS || !ends)
                return std::nullopt;

            return index;
        }

        Result<std::unique_ptr<LayerDecayAssigner>> LayerDecayAssigner::make(
            LayerDecayOptions options) noexcept
        {
            SA_TRY(check_layer_decay_options(options));

            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&options]()
            {
                return std::unique_ptr<LayerDecayAssigner>(
                    new LayerDecayAssigner(std::move(options)));
            });
        }

        LayerDecayAssigner::LayerDecayAssigner(LayerDecayOptions options) noexcept
            : options_(std::move(options))
        {
        }

        Result<GroupAssignment> LayerDecayAssigner::assign(
            SushiRuntime::span<const ParameterBinding> bindings) const noexcept
        {
            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                [this, bindings]() -> Result<GroupAssignment>
            {
                const SushiRuntime::span<const std::string> stem(options_.stem.data(),
                                                                 options_.stem.size());
                const std::optional<std::size_t> largest =
                    largest_block(bindings, options_.prefix);
                SA_FAIL_IF(!largest.has_value(), StatusCode::InvalidDescription,
                           "A layer decay finds no block: no parameter name starts with '{}' "
                           "followed by a block index",
                           options_.prefix);

                const std::size_t layers = options_.layers == 0 ? *largest + 1 : options_.layers;
                SA_FAIL_IF(*largest >= layers, StatusCode::InvalidDescription,
                           "A parameter name states block {}, but the layer decay has {} "
                           "block(s), numbered from 0",
                           *largest, layers);
                SA_TRY(Detail::check_patterns_used(stem, bindings, "The stem of a layer decay"));

                // Group 0 is the stem, groups 1 to L the blocks, group L + 1 everything else.
                GroupAssignment assignment;
                assignment.groups.resize(layers + 2);
                for (std::size_t group = 0; group <= layers; ++group)
                {
                    assignment.groups[group].lr_scale =
                        std::pow(options_.decay, static_cast<double>(layers + 1 - group));
                }

                assignment.group_of.reserve(bindings.size());
                for (const ParameterBinding& binding : bindings)
                {
                    const std::optional<std::size_t> block =
                        block_index_of(binding.name, options_.prefix);

                    std::size_t group = layers + 1;
                    if (block.has_value())
                        group = *block + 1;
                    else if (Optim::matches_any_pattern(stem, binding.name))
                        group = 0;

                    assignment.group_of.push_back(static_cast<std::uint32_t>(group));
                }

                return assignment;
            });
        }

        const LayerDecayOptions& LayerDecayAssigner::options() const noexcept
        {
            return options_;
        }

        Result<std::unique_ptr<ParameterGroupAssigner>> make_layer_decay_assigner(
            const Config::Value& section, std::string_view context) noexcept
        {
            SA_TRY_ASSIGN(LayerDecayOptions options,
                          SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                       [&section, context]()
            {
                return read_options(section, context);
            }));

            SA_TRY(SA_ANNOTATE(check_layer_decay_options(options), "{}", context));
            SA_TRY_ASSIGN(std::unique_ptr<LayerDecayAssigner> made,
                          LayerDecayAssigner::make(std::move(options)));
            std::unique_ptr<ParameterGroupAssigner> base = std::move(made);
            return std::move(base);
        }

    } // namespace Train
} // namespace SushiAI
