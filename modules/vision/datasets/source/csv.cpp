/**************************************************************************/
/* csv.cpp                                                                */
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
 * @file csv.cpp
 * @brief Implements the reader of a dataset kept as a header row and numeric columns.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/datasets/csv.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <system_error>
#include <utility>


#include <SushiAI/failure/status.hpp>

#include "csv_record.hpp"
#include "disk.hpp"

namespace SushiAI::Vision::Datasets
{
    namespace
    {
        /** @brief Names this reader in a message. */
        constexpr std::string_view K_READER = "read_csv";

        /** @brief Holds the extension of the file a split names. */
        constexpr std::string_view K_CSV_EXTENSION = ".csv";

        /** @brief Holds the positions, in a record, of the columns a row of the table takes. */
        struct ColumnPicks
        {
            std::vector<std::size_t> features; /**< Holds the feature columns, in row order. */
            std::vector<std::size_t> targets;  /**< Holds the target columns, in row order. */
            std::optional<std::size_t> weight; /**< Holds the weight column, when named. */
        };

        /** @brief Joins names into "'a', 'b'" for a message. */
        [[nodiscard]] std::string quoted_list(const std::vector<std::string>& names)
        {
            std::string listed;
            for (const std::string& name : names)
            {
                if (!listed.empty())
                    listed.append(", ");

                listed.append("'").append(name).append("'");
            }

            return listed;
        }

        /**
         * @brief Returns the positions of the named columns of a header.
         * @param role Says "feature" or "target" in a message.
         * @return InvalidDescription, with every name of the header, for a name it lacks.
         */
        [[nodiscard]] Result<std::vector<std::size_t>> find_columns(
            const std::vector<std::string>& header, const std::vector<std::string>& names,
            std::string_view role, const std::string& file)
        {
            std::vector<std::size_t> columns;
            columns.reserve(names.size());

            for (const std::string& name : names)
            {
                const auto found = std::find(header.begin(), header.end(), name);
                SA_FAIL_IF(found == header.end(), StatusCode::InvalidDescription,
                           "'{}': {}: the header has no {} column '{}'; it has {}", file,
                           K_READER, role, name, quoted_list(header));

                columns.push_back(static_cast<std::size_t>(found - header.begin()));
            }

            return Result<std::vector<std::size_t>>(std::move(columns));
        }

        /**
         * @brief Chooses the feature and the target columns of a header.
         * @return The picks; InvalidDescription for a name the header lacks, for a column
         *         named as both, and when no feature column is left.
         */
        [[nodiscard]] Result<ColumnPicks> pick_columns(const std::vector<std::string>& header,
                                                       const CSVOptions& options,
                                                       const std::string& file)
        {
            ColumnPicks picks;

            if (!options.weight_column.empty())
            {
                SA_TRY_ASSIGN(const std::vector<std::size_t> found,
                              find_columns(header, {options.weight_column}, "weight", file));
                picks.weight = found.front();
            }

            SA_TRY_ASSIGN(picks.targets, find_columns(header, options.targets, "target", file));
            for (std::size_t column = header.size(); options.targets.empty() && column > 0;
                 --column)
            {
                if (column - 1 != picks.weight)
                {
                    picks.targets.push_back(column - 1);
                    break;
                }
            }

            const auto is_target = [&](std::size_t column)
            {
                return std::find(picks.targets.begin(), picks.targets.end(), column) !=
                       picks.targets.end();
            };

            SA_TRY_ASSIGN(picks.features,
                          find_columns(header, options.features, "feature", file));

            for (std::size_t column = 0; options.features.empty() && column < header.size();
                 ++column)
            {
                if (!is_target(column) && column != picks.weight)
                    picks.features.push_back(column);
            }

            for (std::size_t column : picks.features)
            {
                SA_FAIL_IF(is_target(column), StatusCode::InvalidDescription,
                           "'{}': {}: the column '{}' is named as a feature and as a target",
                           file, K_READER, header[column]);
                SA_FAIL_IF(column == picks.weight, StatusCode::InvalidDescription,
                           "'{}': {}: the column '{}' is named as a feature and as the weight",
                           file, K_READER, header[column]);
            }
            SA_FAIL_IF(picks.weight.has_value() && is_target(*picks.weight),
                       StatusCode::InvalidDescription,
                       "'{}': {}: the column '{}' is named as a target and as the weight", file,
                       K_READER, header[*picks.weight]);

            SA_FAIL_IF(picks.features.empty(), StatusCode::InvalidDescription,
                       "'{}': {}: no column is left as a feature; the header has {}", file,
                       K_READER, quoted_list(header));
            return picks;
        }

        /** @brief Returns the number a whole cell spells, or nothing when it is no finite float. */
        [[nodiscard]] std::optional<float> parse_cell(std::string_view cell) noexcept
        {
            std::string_view digits = Detail::trimmed_cell(cell);

            // std::from_chars takes no plus sign; one is dropped unless a sign follows it.
            if (digits.size() > 1 && digits[0] == '+' && digits[1] != '-' && digits[1] != '+')
                digits.remove_prefix(1);

            double value = 0.0;
            const char* const end = digits.data() + digits.size();
            const std::from_chars_result result = std::from_chars(digits.data(), end, value);

            const bool is_number = !digits.empty() && result.ec == std::errc() &&
                                   result.ptr == end && std::isfinite(value) &&
                                   std::fabs(value) <= std::numeric_limits<float>::max();
            if (!is_number)
                return std::nullopt;

            return static_cast<float>(value);
        }

        /**
         * @brief Reads the header: the first record that is no blank line.
         * @return The names without the spaces around them; InvalidFile for a file with no
         *         record and, with both columns, for a name that occurs twice.
         */
        [[nodiscard]] Result<std::vector<std::string>> read_header(Detail::CSVCursor& cursor)
        {
            std::vector<std::string> header;
            std::size_t line = cursor.line;

            while (cursor.position < cursor.text.size() &&
                   (header.empty() || Detail::is_blank_record(header)))
            {
                line = cursor.line;
                SA_TRY(Detail::read_csv_record(cursor, header));
            }

            SA_FAIL_IF(header.empty() || Detail::is_blank_record(header), StatusCode::InvalidFile,
                       "'{}': {}: the file holds no header row", cursor.file, K_READER);

            for (std::size_t column = 0; column < header.size(); ++column)
            {
                header[column] = std::string(Detail::trimmed_cell(header[column]));

                const auto first = std::find(header.begin(), header.begin() + column,
                                             header[column]);
                SA_FAIL_IF(first != header.begin() + column, StatusCode::InvalidFile,
                           "'{}': line {}: column {}: {}: the name '{}' is also the name of "
                           "column {}",
                           cursor.file, line, column + 1, K_READER, header[column],
                           first - header.begin() + 1);
            }

            return Result<std::vector<std::string>>(std::move(header));
        }

        /**
         * @brief Appends the picked cells of one record to the values of a table.
         * @param line Holds the line the record starts on.
         * @return InvalidFile, with the line, the column and its name, for a cell that is
         *         no finite number.
         */
        [[nodiscard]] Status append_row(const std::vector<std::string>& fields,
                                        const std::vector<std::size_t>& columns,
                                        const std::vector<std::string>& header,
                                        const std::string& file, std::size_t line,
                                        std::vector<float>& values)
        {
            for (std::size_t column : columns)
            {
                const std::optional<float> value = parse_cell(fields[column]);

                SA_FAIL_IF(!value.has_value(), StatusCode::InvalidFile,
                           "'{}': line {}: column {} ('{}'): {}: the cell '{}' is not a finite "
                           "number",
                           file, line, column + 1, header[column], K_READER, fields[column]);

                values.push_back(*value);
            }

            return Status();
        }

        /** @brief Reads one file; may throw what an allocation or a path throws. */
        [[nodiscard]] Result<SampleList> read_checked(const CSVOptions& options,
                                                      const std::filesystem::path& path,
                                                      const ByteSource& source)
        {
            SA_TRY_ASSIGN(const std::string text, source.read(path, K_READER));

            Detail::CSVCursor cursor =
                Detail::open_csv(text, Detail::display_of(path), K_READER);

            SA_TRY_ASSIGN(const std::vector<std::string> header, read_header(cursor));
            SA_TRY_ASSIGN(const ColumnPicks picks, pick_columns(header, options, cursor.file));

            SampleList list;
            list.files.push_back(path);
            list.table.feature_count = static_cast<std::int32_t>(picks.features.size());
            list.table.target_count = static_cast<std::int32_t>(picks.targets.size());

            for (const std::vector<std::size_t>* columns : {&picks.features, &picks.targets})
            {
                for (std::size_t column : *columns)
                    list.table.columns.push_back(header[column]);
            }

            std::vector<std::string> fields;
            while (cursor.position < cursor.text.size())
            {
                const std::size_t line = cursor.line;
                SA_TRY(Detail::read_csv_record(cursor, fields));

                if (Detail::is_blank_record(fields))
                    continue;

                SA_FAIL_IF(fields.size() != header.size(), StatusCode::InvalidFile,
                           "'{}': line {}: {}: the record has {} fields; the header has {}",
                           cursor.file, line, K_READER, fields.size(), header.size());
                SA_TRY(append_row(fields, picks.features, header, cursor.file, line,
                                  list.table.values));
                SA_TRY(append_row(fields, picks.targets, header, cursor.file, line,
                                  list.table.values));
                if (picks.weight.has_value())
                {
                    SA_TRY(append_row(fields, {*picks.weight}, header, cursor.file, line,
                                      list.weights));
                    SA_FAIL_IF(list.weights.back() < 0.0f, StatusCode::InvalidFile,
                               "'{}': line {}: {}: the weight {} is negative", cursor.file, line,
                               K_READER, list.weights.back());
                }

                list.samples.emplace_back();
            }

            SA_FAIL_IF(list.samples.empty(), StatusCode::InvalidFile,
                       "'{}': {}: the file holds no record below its header", cursor.file,
                       K_READER);
            return Result<SampleList>(std::move(list));
        }
    } // namespace

    Result<SampleList> read_csv(const CSVOptions& options) noexcept
    {
        return read_csv(options, Detail::FileSystemSource());
    }

    Result<SampleList> read_csv(const CSVOptions& options, const ByteSource& source) noexcept
    {
        return Detail::at_boundary(K_READER, [&]() -> Result<SampleList>
        {
            if (options.file.empty())
                return read_checked(options,
                                    options.root / (options.split + std::string(K_CSV_EXTENSION)),
                                    source);

            return read_checked(options, options.file.is_relative() ? options.root / options.file
                                                                    : options.file,
                                source);
        }, options.root);
    }
} // namespace SushiAI::Vision::Datasets
