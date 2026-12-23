/**************************************************************************/
/* sample_weights.hpp                                                     */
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
 * @file sample_weights.hpp
 * @brief Declares the reader of the per-image loss weight file.
 * @author Mustafa Garip
 */

#pragma once

#include <filesystem>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/datasets/byte_source.hpp>
#include <SushiAI/vision/datasets/sample.hpp>

namespace SushiAI::Vision::Datasets::Detail
{
    /**
     * @brief Fills list.weights from a "file,weight" CSV whose names are relative to root.
     *
     * A sample the file does not name weighs 1. A name no sample has, a name stated twice, a
     * weight that is not finite and at least 0, and samples packed in one file are refused.
     */
    [[nodiscard]] Status read_sample_weights(const std::filesystem::path& root,
                                             const std::filesystem::path& file,
                                             const ByteSource& source, SampleList& list);
} // namespace SushiAI::Vision::Datasets::Detail
