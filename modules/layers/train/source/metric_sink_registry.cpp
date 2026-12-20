/**************************************************************************/
/* metric_sink_registry.cpp                                               */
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
 * @file metric_sink_registry.cpp
 * @brief Finds the row of a metric sink type and lists the types for a refusal.
 * @author Mustafa Garip
 */

#include <SushiAI/train/metric_sink_registry.hpp>

#include <cstddef>
#include <string>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        Result<const MetricSinkEntry*> find_metric_sink(std::string_view type) noexcept
        {
            return ::SushiAI::Detail::guard_value(
                ::SushiAI::Detail::SeamPhase::Allocate,
                [type]() -> Result<const MetricSinkEntry*>
            {
                const MetricSinkEntry* found = nullptr;
                std::array<std::string_view, K_METRIC_SINK_REGISTRY.size()> types{};
                for (std::size_t index = 0; index < types.size(); ++index)
                {
                    types[index] = K_METRIC_SINK_REGISTRY[index].type;
                    if (types[index] == type)
                        found = &K_METRIC_SINK_REGISTRY[index];
                }

                SA_FAIL_IF(found == nullptr, StatusCode::InvalidDescription,
                           "'{}' is no metric sink; this build has: {}", type,
                           Config::list_quoted(Config::KeySpan(types.data(), types.size())));

                return found;
            });
        }
    } // namespace Train
} // namespace SushiAI
