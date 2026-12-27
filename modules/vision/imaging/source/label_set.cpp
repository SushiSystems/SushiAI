/**************************************************************************/
/* label_set.cpp                                                          */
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
 * @file label_set.cpp
 * @brief Implements the count check and the rules that apply to a whole label set.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/label_set.hpp>

#include <utility>

#include <SushiAI/failure/check.hpp>

namespace SushiAI::Vision::Imaging
{
    namespace Detail
    {
        void check_label_counts(std::size_t classes, std::size_t boxes, std::size_t outlines)
        {
            SA_FATAL_IF(classes != boxes || classes != outlines,
                        "LabelSet: {} classes, {} boxes and {} outlines do not name the same "
                        "objects",
                        classes, boxes, outlines);
        }
    } // namespace Detail

    Labels to_pixel_labels(const FileLabels& labels, ImageSize size)
    {
        const auto width = static_cast<float>(size.width);
        const auto height = static_cast<float>(size.height);

        Labels pixels;
        pixels.reserve(labels.size());

        for (std::size_t i = 0; i < labels.size(); ++i)
        {
            Outline outline = labels.outlines()[i];
            map_outline(outline, width, height, 0.0f, 0.0f);
            pixels.add(labels.classes()[i], to_pixel_box(labels.boxes()[i], size),
                       std::move(outline));
        }

        return pixels;
    }

    FileLabels to_normalized_labels(const Labels& labels, ImageSize size)
    {
        const auto width = static_cast<float>(size.width);
        const auto height = static_cast<float>(size.height);

        FileLabels fractions;
        fractions.reserve(labels.size());

        for (std::size_t i = 0; i < labels.size(); ++i)
        {
            Outline outline = labels.outlines()[i];
            for (Polygon& part : outline)
                for (Point& point : part)
                    point = Point{point.x / width, point.y / height};

            fractions.add(labels.classes()[i], to_normalized_box(labels.boxes()[i], size),
                          std::move(outline));
        }

        return fractions;
    }

    void clip_labels(Labels& labels, ImageSize size) noexcept
    {
        for (std::size_t i = 0; i < labels.size(); ++i)
        {
            labels.box(i) = clip_box(labels.boxes()[i], size);
            labels.outline(i) = clip_outline(labels.outlines()[i], size);
        }
    }

    void remove_empty_boxes(Labels& labels)
    {
        labels.keep_if([&labels](std::size_t index)
        {
            return box_area(labels.boxes()[index]) > 0.0f;
        });
    }
} // namespace SushiAI::Vision::Imaging
