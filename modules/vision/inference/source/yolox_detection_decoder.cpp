/**************************************************************************/
/* yolox_detection_decoder.cpp                                            */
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
 * @file yolox_detection_decoder.cpp
 * @brief Implements YoloxDetectionDecoder.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/inference/yolox_detection_decoder.hpp>

#include <string>
#include <utility>
#include <vector>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/profile/profile.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/detect/detections_nms.hpp>
#include <SushiAI/vision/detect/yolox/yolox_decode.hpp>

#include "labelled_levels.hpp"
#include "yolox_output_stage.hpp"

namespace SushiAI::Vision::Inference
{
    namespace
    {
        /** @brief Refuses an input shape that is not [H, W, C]. */
        [[nodiscard]] Status check_input(const Config::ModelSpec& model) noexcept
        {
            SA_FAIL_IF(model.input_shape.rank() != 3, StatusCode::InvalidDescription,
                       "YOLOX detection requires a rank-3 [H, W, C] input shape; got {}",
                       model.input_shape.to_string());
            return Status();
        }
    } // namespace

    YoloxDetectionDecoder::YoloxDetectionDecoder() = default;

    YoloxDetectionDecoder::~YoloxDetectionDecoder() = default;

    Result<std::unique_ptr<Train::OutputStage>> YoloxDetectionDecoder::make_output_stage(
        const Config::ModelSpec& model) const noexcept
    {
        SA_TRY(check_input(model));
        SA_TRY(Detect::Yolox::read_yolox_task(model.task).status());
        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<Train::OutputStage>(
                std::make_unique<Detail::YoloxOutputStage>(model.input_shape));
        });
    }

    Status YoloxDetectionDecoder::bind(const Config::ModelSpec& model,
                                       SushiRuntime::span<const NN::ModelOutputs::Entry> outputs,
                                       const Train::EvaluationStep& step, std::int64_t batch_size,
                                       HostReadback& readback) noexcept
    {
        SA_TRY(check_input(model));
        SA_FAIL_IF(batch_size < 1, StatusCode::InvalidDescription,
                   "YOLOX detection batch size must be positive; got {}", batch_size);
        SA_TRY_ASSIGN(const Detect::Yolox::YoloxTask parsed,
                      Detect::Yolox::read_yolox_task(model.task));

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
        {
            auto levels = std::make_unique<Detail::LabelledLevels>();
            SA_TRY(levels->bind(outputs, step, batch_size, readback));
            task_ = parsed;
            levels_ = std::move(levels);
            return Status();
        });
    }

    Status YoloxDetectionDecoder::decode_raw(
        const DetectOptions& options, std::vector<std::vector<float>>& detections) noexcept
    {
        SA_FAIL_IF(levels_ == nullptr, StatusCode::InvalidDescription,
                   "YoloxDetectionDecoder::decode_raw called before bind()");

        const float score_threshold =
            options.score_threshold.value_or(default_score_threshold());
        const float suppression_threshold =
            options.suppression_threshold.value_or(default_suppression_threshold());
        const float confidence_floor = options.confidence_floor.value_or(score_threshold);

        {
            SA_ZONE("eval", "decode");
            levels_->collect(confidence_floor, rows_);
        }

        Detect::Yolox::YoloxTask effective_task = task_;
        effective_task.score_threshold = confidence_floor;
        effective_task.suppression.threshold = suppression_threshold;

        Detect::NMSConfig config = Detect::Yolox::make_yolox_nms_config(effective_task);
        if (options.class_mode.has_value())
            config.class_mode = *options.class_mode;
        config.max_detections =
            options.max_detections > 0 ? options.max_detections : Detect::K_MAX_DETECTIONS;

        SA_ZONE("eval", "nms");
        return Detect::select_nms_detections(rows_, config, detections);
    }

    std::string YoloxDetectionDecoder::summary() const
    {
        return SushiLog::format_text("{} levels, {} anchors",
                                     levels_ == nullptr ? 0 : levels_->size(),
                                     levels_ == nullptr ? 0 : levels_->rows_per_image());
    }

    std::unique_ptr<DetectionDecoder> make_yolox_detection_decoder()
    {
        return std::make_unique<YoloxDetectionDecoder>();
    }

} // namespace SushiAI::Vision::Inference
