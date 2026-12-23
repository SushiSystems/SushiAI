/**************************************************************************/
/* csv_record.hpp                                                         */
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
 * @file csv_record.hpp
 * @brief Declares the reader of the records of a CSV text.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include <SushiAI/failure/status.hpp>

namespace SushiAI::Vision::Datasets::Detail
{
    /** @brief Holds the text of one CSV file and the place of its next unread record. */
    struct CSVCursor
    {
        std::string_view text;    /**< Holds the whole file. */
        std::string file;         /**< Names the file in a message. */
        std::string_view reader;  /**< Names the reader in a message. */
        std::size_t position = 0; /**< Counts the bytes read. */
        std::size_t line = 1;     /**< Holds the one-based line of the next unread byte. */
    };

    /**
     * @brief Returns a cursor on the first record of a text, past a UTF-8 byte order mark.
     * @pre @p text and @p reader outlive the cursor.
     */
    [[nodiscard]] CSVCursor open_csv(std::string_view text, std::string file,
                                     std::string_view reader);

    /**
     * @brief Reads the fields of one record and the line break that ends it.
     * @param fields Replaced by the fields; a blank line gives one field of no text.
     * @return InvalidFile, with the line and the column, for a field left open and for a
     *         quote that neither opens nor closes a field.
     * @pre The cursor is not at the end of its text.
     */
    [[nodiscard]] Status read_csv_record(CSVCursor& cursor, std::vector<std::string>& fields);

    /** @brief Reports whether a record is a line with nothing on it. */
    [[nodiscard]] bool is_blank_record(const std::vector<std::string>& fields) noexcept;

    /** @brief Returns a view of a cell without the spaces and tabs around it. */
    [[nodiscard]] std::string_view trimmed_cell(std::string_view cell) noexcept;
} // namespace SushiAI::Vision::Datasets::Detail
