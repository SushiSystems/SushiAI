/**************************************************************************/
/* labels.cpp                                                             */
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
 * @file labels.cpp
 * @brief Implements the label parser: lines, fields, the checks of a row and the duplicates.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/labels.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <limits>
#include <set>
#include <system_error>
#include <utility>
#include <vector>

#include <SushiAI/seam/seam.hpp>

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Holds the bytes that end a line. */
        constexpr std::string_view K_LINE_ENDS = "\r\n";

        /** @brief Holds the bytes that separate two fields. */
        constexpr std::string_view K_FIELD_SEPARATORS = " \t";

        /** @brief Holds the largest coordinate, width or height a row may state. */
        constexpr float K_LARGEST_FRACTION = 1.0f + K_LABEL_COORDINATE_SLACK;

        /** @brief Holds the smallest coordinate a row may state. */
        constexpr float K_SMALLEST_COORDINATE = -K_LABEL_COORDINATE_SLACK;

        /** @brief Holds what one row states; two rows of equal values name one object. */
        struct Row
        {
            std::int32_t class_id = 0;  /**< The class. */
            std::vector<float> numbers; /**< The values after the class, in file order. */

            /** @brief Orders rows by class, then by values. */
            [[nodiscard]] bool operator<(const Row& other) const noexcept
            {
                return class_id != other.class_id ? class_id < other.class_id
                                                  : numbers < other.numbers;
            }
        };

        /** @brief Removes the first line from @p text, its ending included, and returns it. */
        [[nodiscard]] std::string_view take_line(std::string_view& text) noexcept
        {
            const std::size_t length = std::min(text.find_first_of(K_LINE_ENDS), text.size());
            const std::string_view line = text.substr(0, length);
            text.remove_prefix(length);

            const bool is_pair = text.substr(0, 2) == K_LINE_ENDS;
            text.remove_prefix(std::min<std::size_t>(is_pair ? 2 : 1, text.size()));
            return line;
        }

        /** @brief Returns the fields of a line, in order. */
        [[nodiscard]] std::vector<std::string_view> split_fields(std::string_view line)
        {
            std::vector<std::string_view> fields;
            std::size_t start = line.find_first_not_of(K_FIELD_SEPARATORS);

            while (start != std::string_view::npos)
            {
                const std::size_t end =
                    std::min(line.find_first_of(K_FIELD_SEPARATORS, start), line.size());
                fields.push_back(line.substr(start, end - start));
                start = line.find_first_not_of(K_FIELD_SEPARATORS, end);
            }

            return fields;
        }

        /** @brief Reports whether a field count is that of a box row or of a polygon row. */
        [[nodiscard]] bool is_row_length(std::size_t fields) noexcept
        {
            return fields == static_cast<std::size_t>(K_BOX_ROW_FIELDS) ||
                   (fields >= static_cast<std::size_t>(K_POLYGON_ROW_MIN_FIELDS) &&
                    fields % 2 == 1);
        }

        /** @brief Returns a field without the one plus sign that may open a number. */
        [[nodiscard]] std::string_view drop_plus(std::string_view field) noexcept
        {
            const bool has_plus = field.size() > 1 && field[0] == '+' && field[1] != '-';
            return has_plus ? field.substr(1) : field;
        }

        /** @brief Returns the number a whole field states, or why it states none. */
        [[nodiscard]] Result<double> read_number(std::string_view field) noexcept
        {
            const std::string_view digits = drop_plus(field);
            const char* const end = digits.data() + digits.size();
            double number = 0.0;
            const auto [stop, error] = std::from_chars(digits.data(), end, number);

            SA_FAIL_IF(error == std::errc::invalid_argument || stop != end,
                       StatusCode::InvalidFile, "'{}' is not a number", field);
            SA_FAIL_IF(error == std::errc::result_out_of_range, StatusCode::InvalidFile,
                       "'{}' is outside the range of a number", field);

            const double magnitude = std::abs(number);
            SA_FAIL_IF(!(magnitude <= static_cast<double>(std::numeric_limits<float>::max())),
                       StatusCode::InvalidFile, "'{}' is not a finite number a float holds", field);
            SA_FAIL_IF(magnitude != 0.0 && magnitude < std::numeric_limits<double>::min(),
                       StatusCode::InvalidFile, "'{}' is too close to zero to be read", field);

            return number;
        }

        /** @brief Returns the class a field states, checked against the class count. */
        [[nodiscard]] Result<std::int32_t> read_class(std::string_view field,
                                                      std::int32_t class_count) noexcept
        {
            SA_TRY_ASSIGN(const double number, read_number(field));

            SA_FAIL_IF(number < 0.0, StatusCode::InvalidFile, "the class {} is negative", field);
            SA_FAIL_IF(number != std::floor(number), StatusCode::InvalidFile,
                       "the class {} is not a whole number", field);
            SA_FAIL_IF(number >= static_cast<double>(class_count), StatusCode::InvalidFile,
                       "the class {} is out of range; the dataset has {} classes", field,
                       class_count);

            return static_cast<std::int32_t>(number);
        }

        /** @brief Returns the fraction a field states, held to [@p smallest, the largest one]. */
        [[nodiscard]] Result<float> read_fraction(std::string_view field, float smallest) noexcept
        {
            SA_TRY_ASSIGN(const double number, read_number(field));
            const auto fraction = static_cast<float>(number);

            SA_FAIL_IF(fraction < smallest, StatusCode::InvalidFile,
                       "the value {} is negative; the smallest is {}", field, smallest);
            SA_FAIL_IF(fraction > K_LARGEST_FRACTION, StatusCode::InvalidFile,
                       "the value {} is above {}; values are fractions of the image", field,
                       K_LARGEST_FRACTION);

            return fraction;
        }

        /** @brief Reads one row of at least one field. */
        [[nodiscard]] Result<Row> read_row(const std::vector<std::string_view>& fields,
                                           std::int32_t class_count)
        {
            SA_FAIL_IF(!is_row_length(fields.size()), StatusCode::InvalidFile,
                       "a box row has {} fields and a polygon row an odd number from {} on; "
                       "this row has {}",
                       K_BOX_ROW_FIELDS, K_POLYGON_ROW_MIN_FIELDS, fields.size());

            Row row;
            SA_TRY_ASSIGN(row.class_id, read_class(fields[0], class_count));
            row.numbers.reserve(fields.size() - 1);

            const bool is_box = fields.size() == static_cast<std::size_t>(K_BOX_ROW_FIELDS);
            for (std::size_t i = 1; i < fields.size(); ++i)
            {
                const bool is_side = is_box && i > 2;
                SA_TRY_ASSIGN(const float value,
                              read_fraction(fields[i], is_side ? 0.0f : K_SMALLEST_COORDINATE));
                row.numbers.push_back(value);
            }

            return Result<Row>(std::move(row));
        }

        /** @brief Returns the vertices the values of a polygon row pair up to. */
        [[nodiscard]] Polygon pair_vertices(const std::vector<float>& numbers)
        {
            Polygon polygon;
            polygon.reserve(numbers.size() / 2);
            for (std::size_t i = 0; i + 1 < numbers.size(); i += 2)
                polygon.push_back(Point{numbers[i], numbers[i + 1]});

            return polygon;
        }

        /** @brief Returns the box around the vertices of a polygon of at least one vertex. */
        [[nodiscard]] NormalizedBox bounds_of(const Polygon& polygon) noexcept
        {
            Point low = polygon.front();
            Point high = polygon.front();
            for (const Point& point : polygon)
            {
                low = Point{std::min(low.x, point.x), std::min(low.y, point.y)};
                high = Point{std::max(high.x, point.x), std::max(high.y, point.y)};
            }

            return NormalizedBox{(low.x + high.x) / 2.0f, (low.y + high.y) / 2.0f, high.x - low.x,
                                 high.y - low.y};
        }

        /** @brief Appends the object a row states. */
        void append(FileLabels& labels, const Row& row)
        {
            const std::vector<float>& numbers = row.numbers;
            if (numbers.size() + 1 == static_cast<std::size_t>(K_BOX_ROW_FIELDS))
            {
                labels.add(row.class_id,
                           NormalizedBox{numbers[0], numbers[1], numbers[2], numbers[3]});
                return;
            }

            Polygon polygon = pair_vertices(numbers);
            const NormalizedBox box = bounds_of(polygon);
            labels.add(row.class_id, box, std::move(polygon));
        }

        /** @brief Parses every line of a text; an allocation failure leaves as an exception. */
        [[nodiscard]] Result<FileLabels> parse_lines(std::string_view text,
                                                     std::int32_t class_count)
        {
            FileLabels labels;
            std::set<Row> seen;

            for (std::size_t line = 1; !text.empty(); ++line)
            {
                const std::vector<std::string_view> fields = split_fields(take_line(text));
                if (fields.empty())
                    continue;

                Result<Row> row = read_row(fields, class_count);
                SA_TRY(SA_ANNOTATE(row.status(), "parse_label_text: line {}", line));

                const auto [entry, is_new] = seen.insert(std::move(row).value());
                if (is_new)
                    append(labels, *entry);
            }

            return Result<FileLabels>(std::move(labels));
        }
    } // namespace

    Result<FileLabels> parse_label_text(std::string_view text, std::int32_t class_count) noexcept
    {
        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return parse_lines(text, class_count);
        });
    }
} // namespace SushiAI::Vision::Imaging
