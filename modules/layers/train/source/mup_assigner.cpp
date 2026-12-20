/**************************************************************************/
/* mup_assigner.cpp                                                       */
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
 * @file mup_assigner.cpp
 * @brief Implements the assigner that scales the learning rate of hidden weights by the width.
 * @author Mustafa Garip
 */

#include <SushiAI/train/mup_assigner.hpp>

#include <cmath>
#include <iterator>
#include <utility>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/optim/name_pattern.hpp>
#include <SushiAI/seam/seam.hpp>

#include "group_section.hpp"

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Names the member that states the width over the tuned width. */
            constexpr std::string_view K_WIDTH_MULT_KEY = "width_mult";

            /** @brief Names the member that lists the patterns of the weights reading the input. */
            constexpr std::string_view K_READ_IN_KEY = "read_in";

            /** @brief Lists the keys a 'parameter_groups' object of this type may carry. */
            constexpr std::string_view K_KEYS[] = {
                Detail::K_GROUPS_TYPE_KEY, K_WIDTH_MULT_KEY, K_READ_IN_KEY,
            };

            /** @brief Reads the members of @p section; an allocation throw escapes. */
            [[nodiscard]] Result<MuPOptions> read_options(const Config::Value& section,
                                                          std::string_view context)
            {
                const Config::SectionReader reader(section, context);
                SA_TRY(reader.check_object());
                SA_TRY(reader.check_keys(Config::KeySpan(K_KEYS, std::size(K_KEYS))));

                MuPOptions options;
                SA_TRY_ASSIGN(const Config::Value* const width, reader.find(K_WIDTH_MULT_KEY));
                SA_TRY_ASSIGN(options.width_mult,
                              Config::read_real(*width, reader.member(K_WIDTH_MULT_KEY)));
                SA_TRY_ASSIGN(options.read_in, Detail::read_patterns(reader, K_READ_IN_KEY));
                return options;
            }
        } // namespace

        Status check_mup_options(const MuPOptions& options) noexcept
        {
            // The comparison is false for a NaN, which is refused with the values outside.
            SA_FAIL_IF(!(options.width_mult > 0.0) || !std::isfinite(options.width_mult),
                       StatusCode::InvalidDescription,
                       "A width_mult of {} is not positive and finite", options.width_mult);

            for (const std::string& pattern : options.read_in)
                SA_TRY(Optim::check_name_pattern(pattern, "A read_in pattern of a width scaling"));

            return Status();
        }

        Result<std::unique_ptr<MuPAssigner>> MuPAssigner::make(MuPOptions options) noexcept
        {
            SA_TRY(check_mup_options(options));

            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&options]()
            {
                return std::unique_ptr<MuPAssigner>(new MuPAssigner(std::move(options)));
            });
        }

        MuPAssigner::MuPAssigner(MuPOptions options) noexcept : options_(std::move(options))
        {
        }

        Result<GroupAssignment> MuPAssigner::assign(
            SushiRuntime::span<const ParameterBinding> bindings) const noexcept
        {
            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                [this, bindings]() -> Result<GroupAssignment>
            {
                const SushiRuntime::span<const std::string> read_in(options_.read_in.data(),
                                                                    options_.read_in.size());
                SA_TRY(Detail::check_patterns_used(read_in, bindings,
                                                   "The read_in of a width scaling"));

                GroupAssignment assignment;
                assignment.groups.resize(2);
                assignment.groups[K_MUP_HIDDEN_GROUP].lr_scale = 1.0 / options_.width_mult;

                assignment.group_of.reserve(bindings.size());
                for (const ParameterBinding& binding : bindings)
                {
                    const bool hidden = binding.role == NN::ParameterRole::Weight
                                        && !Optim::matches_any_pattern(read_in, binding.name);
                    assignment.group_of.push_back(hidden ? K_MUP_HIDDEN_GROUP
                                                         : K_MUP_BASE_GROUP);
                }

                return assignment;
            });
        }

        const MuPOptions& MuPAssigner::options() const noexcept
        {
            return options_;
        }

        Result<std::unique_ptr<ParameterGroupAssigner>> make_mup_assigner(
            const Config::Value& section, std::string_view context) noexcept
        {
            SA_TRY_ASSIGN(MuPOptions options,
                          SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                       [&section, context]()
            {
                return read_options(section, context);
            }));

            SA_TRY(SA_ANNOTATE(check_mup_options(options), "{}", context));
            SA_TRY_ASSIGN(std::unique_ptr<MuPAssigner> made,
                          MuPAssigner::make(std::move(options)));
            std::unique_ptr<ParameterGroupAssigner> base = std::move(made);
            return std::move(base);
        }

    } // namespace Train
} // namespace SushiAI
