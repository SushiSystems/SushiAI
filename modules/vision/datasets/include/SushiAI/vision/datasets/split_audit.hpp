/**************************************************************************/
/* split_audit.hpp                                                        */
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
 * @file split_audit.hpp
 * @brief Declares the audit of the image, mask and label files of one split.
 * @author Mustafa Garip
 */

#pragma once

#include <string_view>

#include <SushiAI/config/value.hpp>
#include <SushiAI/data/dataset_audit.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/vision/datasets/byte_source.hpp>
#include <SushiAI/vision/datasets/sample.hpp>

namespace SushiAI::Vision::Datasets
{
    /**
     * @brief Opens every file a list names and reports the empty, the missing and the ones
     *        that do not decode, and the boxes of no size or past their image.
     * @return The faults and one digest per sample file that could be read, or OutOfMemory.
     */
    [[nodiscard]] Result<Data::FileAudit> audit_sample_list(const SampleList& list,
                                                            const ByteSource& source) noexcept;

    /**
     * @brief Audits the files of the split a reader section names, on the file system.
     * @return What audit_sample_list() returns, or the reader's failure.
     */
    [[nodiscard]] Result<Data::FileAudit> audit_vision_split(const Config::Value& section,
                                                             std::string_view context) noexcept;
} // namespace SushiAI::Vision::Datasets
