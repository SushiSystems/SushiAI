/**************************************************************************/
/* sample_weights.cpp                                                     */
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
 * @file sample_weights.cpp
 * @brief Implements the parse of the weight file and the match of its names to samples.
 * @author Mustafa Garip
 */

#include "sample_weights.hpp"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "csv_record.hpp"
#include "disk.hpp"

namespace SushiAI::Vision::Datasets::Detail
{
    namespace
    {
        constexpr std::string_view K_READER = "sample_weights";

        constexpr std::string_view K_HEADER = "file,weight";

        /** @brief Holds a stated weight and whether a sample took it. */
        struct Stated
        {
            float weight = 1.0f; /**< The weight. */
            bool used = false;   /**< Whether a sample has this name. */
        };

        /** @brief Reports whether a record is the header "file,weight". */
        [[nodiscard]] bool is_header(const std::vector<std::string>& fields) noexcept
        {
            return fields.size() == 2 && trimmed_cell(fields[0]) == "file" &&
                   trimmed_cell(fields[1]) == "weight";
        }

        /** @brief Reads one record into @p weights, keyed by the sample file it names. */
        [[nodiscard]] Status read_weight(const std::filesystem::path& root,
                                         const std::vector<std::string>& fields, std::size_t line,
                                         const std::string& file,
                                         std::map<std::string, Stated>& weights)
        {
            SA_FAIL_IF(fields.size() != 2, StatusCode::InvalidFile,
                       "'{}': line {}: {}: the record has {} fields; it is 'file,weight'", file,
                       line, K_READER, fields.size());
            const std::string_view name = trimmed_cell(fields[0]);
            const std::string_view number = trimmed_cell(fields[1]);

            double weight = -1.0;
            const char* const end = number.data() + number.size();
            const std::from_chars_result parsed = std::from_chars(number.data(), end, weight);
            SA_FAIL_IF(name.empty() || number.empty() || parsed.ec != std::errc() ||
                           parsed.ptr != end || !std::isfinite(weight) || weight < 0.0,
                       StatusCode::InvalidFile,
                       "'{}': line {}: {}: '{},{}' needs a name and a weight of at least 0", file,
                       line, K_READER, name, number);

            const std::string key =
                (root / std::filesystem::path(std::string(name))).lexically_normal()
                    .generic_string();
            const bool is_new =
                weights.emplace(key, Stated{static_cast<float>(weight), false}).second;
            SA_FAIL_IF(!is_new, StatusCode::InvalidFile,
                       "'{}': line {}: {}: '{}' is stated twice", file, line, K_READER, name);
            return Status();
        }
    } // namespace

    Status read_sample_weights(const std::filesystem::path& root,
                               const std::filesystem::path& file, const ByteSource& source,
                               SampleList& list)
    {
        SA_TRY_ASSIGN(const std::string text, source.read(file, K_READER));
        const std::string display = display_of(file);

        std::map<std::string, Stated> weights;
        std::vector<std::string> fields;
        bool has_header = false;
        CSVCursor cursor = open_csv(text, display, K_READER);
        while (cursor.position < cursor.text.size())
        {
            const std::size_t line = cursor.line;
            SA_TRY(read_csv_record(cursor, fields));

            if (is_blank_record(fields))
                continue;
            if (!has_header)
            {
                SA_FAIL_IF(!is_header(fields), StatusCode::InvalidFile,
                           "'{}': line {}: {}: the header is '{}'", display, line, K_READER,
                           K_HEADER);
                has_header = true;
                continue;
            }
            SA_TRY(read_weight(root, fields, line, display, weights));
        }
        SA_FAIL_IF(!has_header, StatusCode::InvalidFile, "'{}': {}: the file is empty", display,
                   K_READER);

        list.weights.assign(list.samples.size(), 1.0f);
        for (std::size_t i = 0; i < list.samples.size(); ++i)
        {
            const Sample& sample = list.samples[i];
            SA_FAIL_IF(sample.stored.has_value(), StatusCode::InvalidDescription,
                       "'{}': {}: the samples are packed into shared files, which no name "
                       "tells apart",
                       display, K_READER);
            const auto found =
                weights.find(list.files[sample.file].lexically_normal().generic_string());
            if (found != weights.end())
            {
                list.weights[i] = found->second.weight;
                found->second.used = true;
            }
        }
        for (const std::pair<const std::string, Stated>& entry : weights)
        {
            SA_FAIL_IF(!entry.second.used, StatusCode::InvalidDescription,
                       "'{}': {}: no sample is '{}'", display, K_READER, entry.first);
        }
        return Status();
    }
} // namespace SushiAI::Vision::Datasets::Detail
