/**************************************************************************/
/* target_walk.cpp                                                        */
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
 * @file target_walk.cpp
 * @brief Implements the reading of target patterns and the walk over weight slots.
 * @author Mustafa Garip
 */

#include "target_walk.hpp"

#include <cstddef>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/nn/adapter_slot.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/optim/name_pattern.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace Detail
        {
            Status read_target_patterns(const Config::SectionReader& reader, std::string_view key,
                                        std::vector<std::string>& targets)
            {
                const std::string where = reader.member(key);
                SA_TRY_ASSIGN(const Config::Value* const member, reader.find(key));
                SA_TRY_ASSIGN(const std::vector<Config::Value>* const list,
                              Config::read_array(*member, where));
                SA_FAIL_IF(list->empty(), StatusCode::InvalidDescription,
                           "{} must name at least one pattern", where);

                targets.clear();
                for (std::size_t index = 0; index < list->size(); ++index)
                {
                    const std::string entry = Config::entry_of(where, index);
                    SA_TRY_ASSIGN(const std::string* const pattern,
                                  Config::read_string((*list)[index], entry));
                    SA_TRY(Optim::check_name_pattern(*pattern, entry));
                    targets.push_back(*pattern);
                }

                return Status();
            }

            Status for_each_target_slot(
                NN::ModelGraph& model, const std::vector<std::string>& targets,
                std::string_view what,
                const std::function<void(const std::string&, NN::AdapterSlot&)>& visit)
            {
                std::vector<bool> used(targets.size(), false);
                auto ignore = [](const std::string&, auto&)
                {

                };
                auto on_slot = [&targets, &used, &visit](const std::string& name,
                                                         NN::AdapterSlot& slot)
                {
                    bool named = false;
                    for (std::size_t i = 0; i < targets.size(); ++i)
                    {
                        const bool matched = Optim::matches_name_pattern(targets[i], name);
                        used[i] = used[i] || matched;
                        named = named || matched;
                    }

                    if (named)
                        visit(name, slot);
                };
                const NN::StateVisitor visitor(ignore, ignore, on_slot);
                model.walk_state({}, visitor);

                for (std::size_t i = 0; i < used.size(); ++i)
                {
                    SA_FAIL_IF(!used[i], StatusCode::InvalidDescription,
                               "{} '{}' names no layer with a weight", what, targets[i]);
                }

                return Status();
            }
        } // namespace Detail
    } // namespace Train
} // namespace SushiAI
