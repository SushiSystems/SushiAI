/**************************************************************************/
/* multi_scale_section.cpp                                                */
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
 * @file multi_scale_section.cpp
 * @brief Implements the "multi_scale" section and its draw of sizes.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/multi_scale_section.hpp>

#include <algorithm>
#include <iterator>
#include <string>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/dropout_mask.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI::Vision::Training
{
    namespace
    {
        /** @brief Holds the keys the section accepts. */
        constexpr std::string_view K_SIZES_KEY = "sizes";
        constexpr std::string_view K_EVERY_KEY = "every";
        constexpr std::string_view K_KEYS[] = {K_SIZES_KEY, K_EVERY_KEY};

        /** @brief Returns the size @p value states as [height, width]. */
        [[nodiscard]] Result<TrainingSize> read_size(const Config::Value& value,
                                                     const std::string& where)
        {
            SA_TRY_ASSIGN(const std::vector<Config::Value>& extents, value.as_array(where));
            SA_FAIL_IF(extents.size() != 2, StatusCode::InvalidDescription,
                       "{} states [height, width]; it holds {} values", where, extents.size());

            TrainingSize size;
            SA_TRY_ASSIGN(size.height, extents[0].as_int(where));
            SA_TRY_ASSIGN(size.width, extents[1].as_int(where));
            SA_FAIL_IF(size.height < 1 || size.width < 1, StatusCode::InvalidDescription,
                       "{} states a height of {} and a width of {}; both are at least 1", where,
                       size.height, size.width);

            return size;
        }

        /** @brief Returns the sizes of @p section, each once. */
        [[nodiscard]] Result<std::vector<TrainingSize>> read_sizes(
            const Config::SectionReader& reader)
        {
            SA_TRY_ASSIGN(const Config::Value* const member, reader.find(K_SIZES_KEY));
            const std::string where = reader.member(K_SIZES_KEY);
            SA_TRY_ASSIGN(const std::vector<Config::Value>& rows, member->as_array(where));
            SA_FAIL_IF(rows.empty(), StatusCode::InvalidDescription, "{} names no size", where);

            std::vector<TrainingSize> sizes;
            sizes.reserve(rows.size());
            for (const Config::Value& row : rows)
            {
                SA_TRY_ASSIGN(const TrainingSize size, read_size(row, where));
                const bool repeated = std::any_of(
                    sizes.begin(), sizes.end(), [&size](const TrainingSize& other)
                    { return other.height == size.height && other.width == size.width; });
                SA_FAIL_IF(repeated, StatusCode::InvalidDescription,
                           "{} names {} by {} twice", where, size.height, size.width);
                sizes.push_back(size);
            }

            return sizes;
        }

        /** @brief Returns the schedule of a section that is not null. */
        [[nodiscard]] Result<MultiScaleSchedule> read_schedule(const Config::Value& section)
        {
            const Config::SectionReader reader(section, K_MULTI_SCALE_SECTION);
            SA_TRY(reader.check_object());
            SA_TRY(reader.check_keys(Config::KeySpan(K_KEYS, std::size(K_KEYS))));

            MultiScaleSchedule schedule;
            SA_TRY_ASSIGN(schedule.sizes, read_sizes(reader));
            if (reader.has(K_EVERY_KEY))
            {
                SA_TRY_ASSIGN(const Config::Value* const member, reader.find(K_EVERY_KEY));
                SA_TRY_ASSIGN(schedule.every, member->as_int(reader.member(K_EVERY_KEY)));
                SA_FAIL_IF(schedule.every < 1, StatusCode::InvalidDescription,
                           "{} must be at least 1, but is {}", reader.member(K_EVERY_KEY),
                           schedule.every);
            }

            return schedule;
        }
    } // namespace

    Result<std::optional<MultiScaleSchedule>> read_multi_scale_section(
        const Config::Value& section) noexcept
    {
        return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate,
                                              [&]() -> Result<std::optional<MultiScaleSchedule>>
        {
            if (section.is_null())
                return std::optional<MultiScaleSchedule>();

            SA_TRY_ASSIGN(MultiScaleSchedule schedule, read_schedule(section));
            return std::optional<MultiScaleSchedule>(std::move(schedule));
        });
    }

    std::size_t draw_size_index(const MultiScaleSchedule& schedule, std::uint64_t seed,
                                std::uint64_t batch) noexcept
    {
        const std::uint64_t block = batch / static_cast<std::uint64_t>(schedule.every);
        return static_cast<std::size_t>(Graph::splitmix64_at(seed, block)
                                        % schedule.sizes.size());
    }

    Result<std::vector<std::uint64_t>> count_batches_per_size(const MultiScaleSchedule& schedule,
                                                              std::uint64_t seed,
                                                              std::uint64_t batches) noexcept
    {
        return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            std::vector<std::uint64_t> counts(schedule.sizes.size(), 0);
            const std::uint64_t every = static_cast<std::uint64_t>(schedule.every);
            for (std::uint64_t start = 0; start < batches; start += every)
                counts[draw_size_index(schedule, seed, start)] += std::min(every, batches - start);

            return counts;
        });
    }
} // namespace SushiAI::Vision::Training
