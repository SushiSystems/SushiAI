/**************************************************************************/
/* yolox_decode.cpp                                                       */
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
 * @file yolox_decode.cpp
 * @brief Implements the decoding of a YOLOX head's outputs into boxes, scores and detections.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#include <SushiAI/vision/detect/yolox/yolox_decode.hpp>

#include <cmath>
#include <cstddef>

#include <SushiAI/vision/detect/box_format.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Yolox
    {
        namespace
        {
            /** @brief Returns the logistic of a logit. */
            [[nodiscard]] float probability(float logit) noexcept
            {
                return 1.0f / (1.0f + std::exp(-logit));
            }

            /** @brief Returns the cells of one level. */
            [[nodiscard]] std::size_t count_cells(const YoloxLevel& level) noexcept
            {
                return static_cast<std::size_t>(level.height * level.width);
            }

            /** @brief Returns InvalidDescription unless an output holds the values it needs. */
            [[nodiscard]] Status check_output(std::size_t level, const char* name,
                                              std::size_t held, std::size_t needed) noexcept
            {
                SA_FAIL_IF(held != needed, StatusCode::InvalidDescription,
                           "decode_yolox: level {} holds {} {} values; its cells need {}", level,
                           held, name, needed);

                return Status();
            }

            /** @brief Returns InvalidDescription unless a level has cells and fitting outputs. */
            [[nodiscard]] Status check_level(const YoloxLevel& level, std::size_t index,
                                             std::size_t batch, std::size_t classes) noexcept
            {
                SA_FAIL_IF(level.height < 1 || level.width < 1, StatusCode::InvalidDescription,
                           "decode_yolox: level {} is a grid of {} by {}; each side must be above "
                           "0",
                           index, level.height, level.width);
                SA_FAIL_IF(!std::isfinite(level.stride) || !(level.stride > 0.0f),
                           StatusCode::InvalidDescription,
                           "decode_yolox: level {} has a stride of {}; it must be above 0", index,
                           level.stride);

                const std::size_t cells = batch * count_cells(level);
                SA_TRY(check_output(index, "class", level.classes.size(), cells * classes));
                SA_TRY(check_output(index, "box", level.boxes.size(), cells * K_BOX_VALUES));
                return check_output(index, "objectness", level.objectness.size(), cells);
            }

            /** @brief Decodes the cells of one level and image into rows that follow each other. */
            void decode_cells(const YoloxLevel& level, std::size_t image, std::size_t classes,
                              float* boxes, float* scores) noexcept
            {
                const std::size_t first = image * count_cells(level);
                const float* raw = level.boxes.data() + first * K_BOX_VALUES;
                const float* logits = level.classes.data() + first * classes;
                const float* objectness = level.objectness.data() + first;

                for (std::int64_t row = 0; row < level.height; ++row)
                {
                    for (std::int64_t column = 0; column < level.width; ++column)
                    {
                        boxes[0] = (static_cast<float>(column) + raw[0]) * level.stride;
                        boxes[1] = (static_cast<float>(row) + raw[1]) * level.stride;
                        boxes[2] = std::exp(raw[2]) * level.stride;
                        boxes[3] = std::exp(raw[3]) * level.stride;

                        const float object = probability(*objectness);
                        for (std::size_t c = 0; c < classes; ++c)
                            scores[c] = object * probability(logits[c]);

                        raw += K_BOX_VALUES;
                        boxes += K_BOX_VALUES;
                        logits += classes;
                        scores += classes;
                        ++objectness;
                    }
                }
            }
        } // namespace

        Status decode_yolox(SushiRuntime::span<const YoloxLevel> levels, std::int64_t batch,
                            std::int64_t classes, YoloxDecoded& decoded) noexcept
        {
            SA_FAIL_IF(levels.empty(), StatusCode::InvalidDescription,
                       "decode_yolox: a head needs at least one level");
            SA_FAIL_IF(batch < 1 || classes < 1, StatusCode::InvalidDescription,
                       "decode_yolox: a batch of {} and {} classes; each must be above 0", batch,
                       classes);

            const auto images = static_cast<std::size_t>(batch);
            const auto width = static_cast<std::size_t>(classes);
            std::size_t anchors = 0;
            for (std::size_t index = 0; index < levels.size(); ++index)
            {
                SA_TRY(check_level(levels[index], index, images, width));
                anchors += count_cells(levels[index]);
            }

            decoded.shape = PredictionShape{batch, static_cast<std::int64_t>(anchors), classes};
            decoded.boxes.resize(images * anchors * K_BOX_VALUES);
            decoded.scores.resize(images * anchors * width);

            std::size_t written = 0;
            for (std::size_t image = 0; image < images; ++image)
            {
                for (const YoloxLevel& level : levels)
                {
                    decode_cells(level, image, width,
                                 decoded.boxes.data() + written * K_BOX_VALUES,
                                 decoded.scores.data() + written * width);
                    written += count_cells(level);
                }
            }

            return Status();
        }

        NMSConfig make_yolox_nms_config(const YoloxTask& task) noexcept
        {
            NMSConfig config;
            config.confidence_threshold = task.score_threshold;
            config.iou_threshold = task.suppression.threshold;
            config.criterion = task.suppression.criterion;
            config.distance_exponent = task.suppression.distance_exponent;
            config.label_mode = LabelMode::BestClass;
            config.class_mode = ClassMode::ClassAware;
            return config;
        }

        Status select_yolox_detections(SushiRuntime::span<const YoloxLevel> levels,
                                       std::int64_t batch, std::int64_t classes,
                                       const YoloxTask& task,
                                       std::vector<std::vector<float>>& detections) noexcept
        {
            YoloxDecoded decoded;
            SA_TRY(decode_yolox(levels, batch, classes, decoded));

            return select_nms_detections({decoded.boxes.data(), decoded.boxes.size()},
                                         {decoded.scores.data(), decoded.scores.size()},
                                         decoded.shape, make_yolox_nms_config(task), detections);
        }

    } // namespace Vision::Detect::Yolox
} // namespace SushiAI
