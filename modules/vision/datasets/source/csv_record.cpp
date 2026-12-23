/**************************************************************************/
/* csv_record.cpp                                                         */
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
 * @file csv_record.cpp
 * @brief Implements the reader of the records of a CSV text.
 * @author Mustafa Garip
 */

#include "csv_record.hpp"

#include <utility>

namespace SushiAI::Vision::Datasets::Detail
{
    namespace
    {
        /** @brief Holds the three bytes a UTF-8 file may open with. */
        constexpr std::string_view K_BYTE_ORDER_MARK = "\xEF\xBB\xBF";

        /** @brief Lists the bytes dropped around a cell. */
        constexpr std::string_view K_CELL_PADDING = " \t";

        /** @brief Reports whether a byte ends a field that is not quoted. */
        [[nodiscard]] constexpr bool ends_field(char c) noexcept
        {
            return c == ',' || c == '\n' || c == '\r';
        }

        /**
         * @brief Reads a quoted field after its opening quote; a doubled quote is one quote.
         * @return InvalidFile, with the line of the opening quote, for a field left open,
         *         and with the column for text after the closing quote.
         */
        [[nodiscard]] Status read_quoted_field(CSVCursor& cursor, std::size_t column,
                                               std::string& field)
        {
            const std::size_t opened = cursor.line;

            for (++cursor.position;; ++cursor.position)
            {
                SA_FAIL_IF(cursor.position >= cursor.text.size(), StatusCode::InvalidFile,
                           "'{}': line {}: column {}: {}: the quoted field is not closed",
                           cursor.file, opened, column, cursor.reader);

                const char c = cursor.text[cursor.position];
                const bool is_doubled = c == '"' && cursor.position + 1 < cursor.text.size() &&
                                        cursor.text[cursor.position + 1] == '"';
                if (c == '"' && !is_doubled)
                    break;

                if (is_doubled)
                    ++cursor.position;
                if (c == '\n')
                    ++cursor.line;

                field.push_back(c);
            }

            ++cursor.position;
            SA_FAIL_IF(cursor.position < cursor.text.size() &&
                           !ends_field(cursor.text[cursor.position]),
                       StatusCode::InvalidFile,
                       "'{}': line {}: column {}: {}: text follows the closing quote of the field",
                       cursor.file, cursor.line, column, cursor.reader);
            return Status();
        }

        /** @brief Reads a field with no quote around it; InvalidFile for a quote inside it. */
        [[nodiscard]] Status read_plain_field(CSVCursor& cursor, std::size_t column,
                                              std::string& field)
        {
            for (; cursor.position < cursor.text.size() &&
                   !ends_field(cursor.text[cursor.position]);
                 ++cursor.position)
            {
                SA_FAIL_IF(cursor.text[cursor.position] == '"', StatusCode::InvalidFile,
                           "'{}': line {}: column {}: {}: a quote stands inside a field that "
                           "does not open with one",
                           cursor.file, cursor.line, column, cursor.reader);

                field.push_back(cursor.text[cursor.position]);
            }

            return Status();
        }
    } // namespace

    CSVCursor open_csv(std::string_view text, std::string file, std::string_view reader)
    {
        CSVCursor cursor;
        cursor.text = text;
        cursor.file = std::move(file);
        cursor.reader = reader;
        if (text.substr(0, K_BYTE_ORDER_MARK.size()) == K_BYTE_ORDER_MARK)
            cursor.position = K_BYTE_ORDER_MARK.size();
        return cursor;
    }

    Status read_csv_record(CSVCursor& cursor, std::vector<std::string>& fields)
    {
        fields.clear();

        for (bool has_more = true; has_more;)
        {
            const bool is_quoted = cursor.position < cursor.text.size() &&
                                   cursor.text[cursor.position] == '"';

            fields.emplace_back();
            if (is_quoted)
                SA_TRY(read_quoted_field(cursor, fields.size(), fields.back()));
            else
                SA_TRY(read_plain_field(cursor, fields.size(), fields.back()));

            has_more = cursor.position < cursor.text.size() &&
                       cursor.text[cursor.position] == ',';
            if (has_more)
                ++cursor.position;
        }

        if (cursor.position < cursor.text.size() && cursor.text[cursor.position] == '\r')
            ++cursor.position;
        if (cursor.position < cursor.text.size() && cursor.text[cursor.position] == '\n')
            ++cursor.position;

        ++cursor.line;
        return Status();
    }

    bool is_blank_record(const std::vector<std::string>& fields) noexcept
    {
        return fields.size() == 1 && fields[0].empty();
    }

    std::string_view trimmed_cell(std::string_view cell) noexcept
    {
        const std::size_t first = cell.find_first_not_of(K_CELL_PADDING);
        if (first == std::string_view::npos)
            return std::string_view();

        return cell.substr(first, cell.find_last_not_of(K_CELL_PADDING) - first + 1);
    }
} // namespace SushiAI::Vision::Datasets::Detail
