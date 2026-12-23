/**************************************************************************/
/* target_walk.hpp                                                        */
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
 * @file target_walk.hpp
 * @brief Declares the reading of a "targets" list and the walk over the slots it names.
 * @author Mustafa Garip
 */

#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Config
    {
        class SectionReader;
    } // namespace Config

    namespace NN
    {
        class AdapterSlot;
        class ModelGraph;
    } // namespace NN

    namespace Train
    {
        namespace Detail
        {
            /**
             * @brief Replaces @p targets with the name patterns listed under @p key.
             * @return InvalidDescription for an absent key, a list that is empty or an entry
             *         that is no name pattern.
             */
            [[nodiscard]] Status read_target_patterns(const Config::SectionReader& reader,
                                                      std::string_view key,
                                                      std::vector<std::string>& targets);

            /**
             * @brief Calls @p visit with every weight slot a pattern of @p targets names.
             * @param what Names a pattern in a refusal, "the adapter target".
             * @return InvalidDescription for a pattern that names no layer with a weight.
             */
            [[nodiscard]] Status for_each_target_slot(
                NN::ModelGraph& model, const std::vector<std::string>& targets,
                std::string_view what,
                const std::function<void(const std::string&, NN::AdapterSlot&)>& visit);
        } // namespace Detail
    } // namespace Train
} // namespace SushiAI
