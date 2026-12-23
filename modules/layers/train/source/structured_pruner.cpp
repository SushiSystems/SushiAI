/**************************************************************************/
/* structured_pruner.cpp                                                  */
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
 * @file structured_pruner.cpp
 * @brief Keeps the best channels and narrows the model file.
 * @author Mustafa Garip
 */

#include <SushiAI/train/structured_pruner.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>

#include <SushiAI/config/value.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Returns @p attributes with @p key holding @p value. */
            [[nodiscard]] Result<Config::Value> with_width(const Config::Value& attributes,
                                                           const std::string& key,
                                                           std::int64_t value)
            {
                std::vector<std::string> keys = attributes.keys();
                std::vector<Config::Value> values;
                values.reserve(keys.size());
                for (const std::string& name : keys)
                {
                    SA_TRY_ASSIGN(const Config::Value& stated, attributes.at(name, "a row"));
                    values.push_back(name == key ? Config::Value::integer(value) : stated);
                }
                SA_FAIL_IF(std::find(keys.begin(), keys.end(), key) == keys.end(),
                           StatusCode::InvalidDescription, "a pruned row states no '{}'", key);

                return Result<Config::Value>(
                    Config::Value::object(std::move(keys), std::move(values)));
            }
        } // namespace

        Result<KeptChannels> keep_channels(const std::vector<ChannelGroup>& groups,
                                           const std::vector<std::vector<double>>& scores,
                                           double sparsity) noexcept
        {
            SA_FAIL_IF(!(sparsity >= 0.0 && sparsity < 1.0), StatusCode::InvalidDescription,
                       "a sparsity of {} is not in [0, 1)", sparsity);
            SA_FAIL_IF(scores.size() != groups.size(), StatusCode::InvalidDescription,
                       "{} scored groups against {} groups", scores.size(), groups.size());

            return SushiAI::Detail::guard_value(
                SushiAI::Detail::SeamPhase::Allocate, [&]() -> Result<KeptChannels>
            {
                KeptChannels kept;
                for (std::size_t g = 0; g < groups.size(); ++g)
                {
                    const auto channels = static_cast<std::size_t>(groups[g].channels);
                    SA_FAIL_IF(scores[g].size() != channels, StatusCode::InvalidDescription,
                               "group {} scores {} of its {} channels", g, scores[g].size(),
                               channels);
                    const std::size_t count = std::max<std::size_t>(
                        1, static_cast<std::size_t>(std::llround(
                               (1.0 - sparsity) * static_cast<double>(channels))));
                    std::vector<std::int64_t> order(channels);
                    std::iota(order.begin(), order.end(), std::int64_t{0});
                    std::stable_sort(order.begin(), order.end(),
                                     [&](std::int64_t a, std::int64_t b)
                    {
                        return scores[g][static_cast<std::size_t>(a)] >
                               scores[g][static_cast<std::size_t>(b)];
                    });
                    order.resize(count);
                    std::sort(order.begin(), order.end());
                    kept.push_back(std::move(order));
                }

                return kept;
            });
        }

        Result<Config::ModelSpec> narrow_model(const Config::ModelSpec& spec,
                                               const std::vector<ChannelGroup>& groups,
                                               const KeptChannels& kept) noexcept
        {
            SA_FAIL_IF(kept.size() != groups.size(), StatusCode::InvalidDescription,
                       "{} kept groups against {} groups", kept.size(), groups.size());

            return SushiAI::Detail::guard_value(
                SushiAI::Detail::SeamPhase::Allocate, [&]() -> Result<Config::ModelSpec>
            {
                Config::ModelSpec narrowed = spec;
                for (std::size_t g = 0; g < groups.size(); ++g)
                {
                    Config::LayerSpec& layer = narrowed.layers[groups[g].producer];
                    const std::string key = layer.type == "conv2d" ? "filters" : "units";
                    SA_TRY_ASSIGN(layer.attributes,
                                  with_width(layer.attributes, key,
                                             static_cast<std::int64_t>(kept[g].size())));
                }

                return narrowed;
            });
        }

    } // namespace Train
} // namespace SushiAI
