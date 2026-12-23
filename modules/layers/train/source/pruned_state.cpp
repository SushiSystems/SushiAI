/**************************************************************************/
/* pruned_state.cpp                                                       */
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
 * @file pruned_state.cpp
 * @brief Copies the kept slices of the state into the narrowed model.
 * @author Mustafa Garip
 */

#include <SushiAI/train/pruned_state.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <numeric>
#include <string>

#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Names the indices an entry keeps along each axis it narrows. */
            using AxisKeeps = std::map<std::string, std::map<int, std::vector<std::int64_t>>>;

            /** @brief Returns the slices of the entries the groups narrow. */
            [[nodiscard]] AxisKeeps narrowed_axes(const Config::ModelSpec& spec,
                                                  const std::vector<ChannelGroup>& groups,
                                                  const KeptChannels& kept)
            {
                AxisKeeps axes;
                for (std::size_t g = 0; g < groups.size(); ++g)
                {
                    const ChannelGroup& group = groups[g];
                    const std::string producer = std::to_string(group.producer);
                    axes[producer + ".weight"][0] = kept[g];
                    axes[producer + ".bias"][0] = kept[g];
                    for (const std::size_t norm : group.norms)
                    {
                        for (const char* const entry :
                             {".weight", ".bias", ".running_mean", ".running_var"})
                            axes[std::to_string(norm) + entry][0] = kept[g];
                    }

                    // A flattened map holds its channels last, so each position repeats them.
                    std::vector<std::int64_t> inputs;
                    for (std::int64_t p = 0; p < group.positions; ++p)
                    {
                        for (const std::int64_t c : kept[g])
                            inputs.push_back(p * group.channels + c);
                    }
                    const bool convolution = spec.layers[group.consumer].type == "conv2d";
                    axes[std::to_string(group.consumer) + ".weight"][convolution ? 3 : 1] =
                        std::move(inputs);
                }

                return axes;
            }

            /** @brief Returns the values of @p source at the kept indices of each axis. */
            [[nodiscard]] std::vector<double> gather(
                const std::vector<double>& source, const Shape& shape,
                const std::map<int, std::vector<std::int64_t>>& axes)
            {
                std::vector<double> values{0.0};
                std::vector<std::int64_t> offsets{0};
                for (std::int32_t axis = 0; axis < shape.rank(); ++axis)
                {
                    std::vector<std::int64_t> indices;
                    const auto narrowed = axes.find(axis);
                    if (narrowed != axes.end())
                        indices = narrowed->second;
                    else
                    {
                        indices.resize(static_cast<std::size_t>(shape[axis]));
                        std::iota(indices.begin(), indices.end(), std::int64_t{0});
                    }

                    std::vector<std::int64_t> next;
                    next.reserve(offsets.size() * indices.size());
                    for (const std::int64_t offset : offsets)
                    {
                        for (const std::int64_t index : indices)
                            next.push_back(offset * shape[axis] + index);
                    }
                    offsets = std::move(next);
                }

                values.clear();
                values.reserve(offsets.size());
                for (const std::int64_t offset : offsets)
                    values.push_back(source[static_cast<std::size_t>(offset)]);

                return values;
            }
        } // namespace

        Status copy_kept_state(NN::ModelState& from, NN::ModelState& to,
                               const Config::ModelSpec& spec,
                               const std::vector<ChannelGroup>& groups,
                               const KeptChannels& kept) noexcept
        {
            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
            {
                const AxisKeeps axes = narrowed_axes(spec, groups, kept);
                const std::map<int, std::vector<std::int64_t>> whole;
                for (const NN::StateEntry& entry : to.entries())
                {
                    Shape source_shape;
                    bool found = false;
                    for (const NN::StateEntry& held : from.entries())
                    {
                        if (held.name == entry.name)
                        {
                            source_shape = held.shape;
                            found = true;
                        }
                    }
                    SA_FAIL_IF(!found, StatusCode::InvalidDescription,
                               "the pruned model's '{}' is no entry of the model", entry.name);

                    SA_TRY_ASSIGN(SushiBLAS::Tensor* const source, from.tensor(entry.name));
                    SA_TRY_ASSIGN(const std::vector<double> values, read_reals(*source));
                    const auto narrowed = axes.find(entry.name);
                    const std::vector<double> gathered = gather(
                        values, source_shape, narrowed == axes.end() ? whole : narrowed->second);
                    SA_FAIL_IF(static_cast<std::int64_t>(gathered.size()) !=
                                   entry.shape.num_elements(),
                               StatusCode::InvalidDescription,
                               "'{}' keeps {} values, but the pruned model holds {}",
                               entry.name, gathered.size(), entry.shape.num_elements());

                    SA_TRY_ASSIGN(SushiBLAS::Tensor* const target, to.tensor(entry.name));
                    SA_TRY(write_reals(*target, SushiRuntime::span<const double>(
                                                    gathered.data(), gathered.size())));
                }

                return Status();
            });
        }

    } // namespace Train
} // namespace SushiAI
