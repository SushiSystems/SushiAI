/**************************************************************************/
/* ground_truth.cpp                                                       */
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
 * @file ground_truth.cpp
 * @brief Implements the padding of label rows into a batch of pixel corner boxes.
 * @author Mustafa Garip
 * @see modules/vision/detect/include/SushiAI/vision/detect/ground_truth.md
 */

#include <SushiAI/vision/detect/ground_truth.hpp>

#include <algorithm>
#include <cstddef>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/box_format.hpp>

namespace SushiAI
{
    namespace Vision::Detect
    {
        namespace
        {
            /** @brief Returns InvalidDescription unless every row names an image of @p batch. */
            [[nodiscard]] Status check_rows(const GroundTruthRows& rows,
                                            std::int64_t batch) noexcept
            {
                SA_FAIL_IF(batch < 1, StatusCode::InvalidDescription,
                           "ground truth is padded into a positive batch; got batch {}", batch);

                const std::size_t count = rows.image_indices.size();
                SA_FAIL_IF(rows.classes.size() != count
                               || rows.boxes.size() != count * K_BOX_VALUES,
                           StatusCode::InvalidDescription,
                           "ground truth comes as [n], [n] and [n, 4] rows; got {}, {} and {} "
                           "values",
                           count, rows.classes.size(), rows.boxes.size());

                for (std::size_t row = 0; row < count; ++row)
                {
                    const std::int64_t image = rows.image_indices[row];
                    SA_FAIL_IF(image < 0 || image >= batch, StatusCode::InvalidDescription,
                               "ground-truth row {} names image {} in a batch of {}", row, image,
                               batch);
                }
                return Status();
            }

            /** @brief Sizes @p padded for @p batch images of @p max_boxes empty rows. */
            void clear_batch(GroundTruthBatch& padded, std::int64_t batch, std::int64_t max_boxes)
            {
                const std::size_t slots = static_cast<std::size_t>(batch * max_boxes);
                padded.batch = batch;
                padded.max_boxes = max_boxes;
                padded.labels.assign(slots, 0);
                padded.boxes.assign(slots * K_BOX_VALUES, 0.0f);
                padded.valid.assign(slots, 0);
                padded.weights.clear();
            }
        } // namespace

        Status pad_ground_truth(const GroundTruthRows& rows, std::int64_t batch, float image_width,
                                float image_height, GroundTruthBatch& padded) noexcept
        {
            SA_TRY(check_rows(rows, batch));

            // Holds the rows of each image, then the next free row of it while they are placed.
            std::vector<std::int64_t> filled(static_cast<std::size_t>(batch), 0);
            for (const std::int64_t image : rows.image_indices)
                ++filled[static_cast<std::size_t>(image)];

            const std::int64_t max_boxes = *std::max_element(filled.begin(), filled.end());
            clear_batch(padded, batch, max_boxes);
            std::fill(filled.begin(), filled.end(), 0);

            for (std::size_t row = 0; row < rows.image_indices.size(); ++row)
            {
                const std::int64_t image = rows.image_indices[row];
                const std::int64_t place = filled[static_cast<std::size_t>(image)]++;
                const std::size_t slot = static_cast<std::size_t>(image * max_boxes + place);

                const float* const fraction = rows.boxes.data() + row * K_BOX_VALUES;
                const float centred[K_BOX_VALUES] = {
                    fraction[0] * image_width, fraction[1] * image_height,
                    fraction[2] * image_width, fraction[3] * image_height};
                xywh_to_xyxy(SushiRuntime::span<const float>(centred, K_BOX_VALUES),
                             SushiRuntime::span<float>(padded.boxes.data() + slot * K_BOX_VALUES,
                                                       K_BOX_VALUES));

                padded.labels[slot] = rows.classes[row];
                // A row whose centre is the origin is one a loader padded with zeros.
                padded.valid[slot] = centred[0] + centred[1] > 0.0f ? 1 : 0;
            }
            return Status();
        }

        void scale_boxes(GroundTruthBatch& truth, float width_scale, float height_scale) noexcept
        {
            for (std::size_t value = 0; value < truth.boxes.size(); ++value)
                truth.boxes[value] *= value % 2 == 0 ? width_scale : height_scale;
        }

    } // namespace Vision::Detect
} // namespace SushiAI
