/**************************************************************************/
/* list_sources.hpp                                                       */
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
 * @file list_sources.hpp
 * @brief Declares the sample list seen as the image and mask sources of imaging.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/datasets/byte_source.hpp>
#include <SushiAI/vision/datasets/sample.hpp>
#include <SushiAI/vision/imaging/mask_source.hpp>
#include <SushiAI/vision/imaging/sample_source.hpp>

namespace SushiAI::Vision::Datasets::Detail
{
    /** @brief Supplies the colour images and the labels of a sample list. */
    class ListImages final : public Imaging::SampleSource
    {
        public:
            /** @brief Views a list and a source, which outlive this. */
            ListImages(const SampleList& list, const ByteSource& source) noexcept
                : list_(&list), source_(&source)
            {

            }

            [[nodiscard]] std::size_t size() const noexcept override;

            [[nodiscard]] Status load(std::size_t index, Imaging::Image& image,
                                      Imaging::FileLabels& labels) const override;

        private:
            /// @brief Points at the list, which the caller keeps alive.
            const SampleList* list_;

            /// @brief Points at the source the images are read through.
            const ByteSource* source_;
    };

    /** @brief Supplies the masks of a sample list. */
    class ListMasks final : public Imaging::MaskSource
    {
        public:
            /** @brief Views a list and a source, which outlive this. */
            ListMasks(const SampleList& list, const ByteSource& source) noexcept
                : list_(&list), source_(&source)
            {

            }

            [[nodiscard]] Status load(std::size_t index, Imaging::Image& mask) const override;

        private:
            /// @brief Points at the list, which the caller keeps alive.
            const SampleList* list_;

            /// @brief Points at the source the masks are read through.
            const ByteSource* source_;
    };
} // namespace SushiAI::Vision::Datasets::Detail
