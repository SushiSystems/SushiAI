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

#include <cstddef>
#include <string>
#include <string_view>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/profile/profile.hpp>
#include <SushiAI/vision/detect/detections_nms.hpp>
#include <SushiAI/vision/detect/yolox/yolox_head_contract.hpp>

namespace SushiAI::Vision::Inference
{
    namespace
    {
        /** @brief Rank of a YOLOX NHWC port tensor. */
        constexpr std::int64_t K_YOLOX_PORT_RANK = 4;

        /** @brief Ports published per YOLOX pyramid level: classes, boxes, objectness. */
        constexpr std::size_t K_YOLOX_PORTS_PER_LEVEL = 3;

        /** @brief Looks up and validates one YOLOX output port of @p level. */
        [[nodiscard]] Result<const SushiBLAS::Tensor*> yolox_port(
            const Train::EvaluationStep& step, std::size_t level, std::string_view role,
            std::int64_t channels) noexcept
        {
            const std::string name = Detect::Yolox::yolox_port_name(level, role);
            SA_TRY_ASSIGN(const SushiBLAS::Tensor* const tensor, step.output(name));
            SA_FAIL_IF(tensor->rank != K_YOLOX_PORT_RANK ||
                           (channels > 0 && tensor->shape[3] != channels),
                       StatusCode::InvalidDescription,
                       "YOLOX port '{}' has rank {} and {} channels; expected [B, H, W, C]", name,
                       tensor->rank, tensor->rank == K_YOLOX_PORT_RANK ? tensor->shape[3] : 0);
            return tensor;
        }
    } // namespace

    Status YoloxDetectionDecoder::bind(const Config::ModelSpec& model,
                                       SushiRuntime::span<const NN::ModelOutputs::Entry> outputs,
                                       const Train::EvaluationStep& step, std::int64_t batch_size,
                                       HostReadback& readback) noexcept
    {
        SA_FAIL_IF(model.input_shape.rank() != 3, StatusCode::InvalidDescription,
                   "YOLOX detection requires a rank-3 [H, W, C] input shape; got {}",
                   model.input_shape.to_string());
        SA_FAIL_IF(batch_size < 1, StatusCode::InvalidDescription,
                   "YOLOX detection batch size must be positive; got {}", batch_size);

        SA_TRY_ASSIGN(const Detect::Yolox::YoloxTask parsed,
                      Detect::Yolox::read_yolox_task(model.task));

        SA_FAIL_IF(outputs.empty() || outputs.size() % K_YOLOX_PORTS_PER_LEVEL != 0,
                   StatusCode::InvalidDescription,
                   "YOLOX model publishes {} outputs; expected 3 ports per level", outputs.size());

        const std::size_t count = outputs.size() / K_YOLOX_PORTS_PER_LEVEL;
        std::vector<Detect::Yolox::YoloxLevel> bound_levels;
        bound_levels.reserve(count);

        const Shape& input = model.input_shape;
        std::int64_t classes = 0;
        std::int64_t published_batch = 0;

        for (std::size_t level = 0; level < count; ++level)
        {
            SA_TRY_ASSIGN(const SushiBLAS::Tensor* const scores,
                          yolox_port(step, level, Detect::Yolox::K_YOLOX_CLASSES, 0));
            SA_TRY_ASSIGN(
                const SushiBLAS::Tensor* const boxes,
                yolox_port(step, level, Detect::Yolox::K_YOLOX_BOXES,
                           static_cast<std::int64_t>(Detect::Yolox::K_YOLOX_BOX_CHANNELS)));
            SA_TRY_ASSIGN(
                const SushiBLAS::Tensor* const objectness,
                yolox_port(step, level, Detect::Yolox::K_YOLOX_OBJECTNESS,
                           static_cast<std::int64_t>(Detect::Yolox::K_YOLOX_OBJECTNESS_CHANNELS)));

            const std::int64_t height = scores->shape[1];
            const std::int64_t width = scores->shape[2];
            SA_FAIL_IF(height < 1 || width < 1 || input[0] % height != 0 || input[1] % width != 0 ||
                           input[0] / height != input[1] / width,
                       StatusCode::InvalidDescription,
                       "YOLOX level {} is {} by {} cells; stride does not divide {} by {} input",
                       level, height, width, input[0], input[1]);
            SA_FAIL_IF(level != 0 && (scores->shape[3] != classes || scores->shape[0] != published_batch),
                       StatusCode::InvalidDescription,
                       "YOLOX level {} disagrees with level 0 on batch or class count", level);

            classes = scores->shape[3];
            published_batch = scores->shape[0];

            Detect::Yolox::YoloxLevel bound;
            bound.height = height;
            bound.width = width;
            bound.stride = static_cast<float>(input[0] / height);
            SA_TRY_ASSIGN(bound.classes, readback.bind(*scores));
            SA_TRY_ASSIGN(bound.boxes, readback.bind(*boxes));
            SA_TRY_ASSIGN(bound.objectness, readback.bind(*objectness));
            bound_levels.push_back(bound);
        }

        SA_FAIL_IF(published_batch != batch_size, StatusCode::InvalidDescription,
                   "YOLOX model publishes batches of {} images; expected {}", published_batch,
                   batch_size);

        task_ = parsed;
        levels_ = std::move(bound_levels);
        batch_size_ = batch_size;
        classes_ = classes;
        return Status();
    }

    Status YoloxDetectionDecoder::decode_raw(
        const DetectOptions& options, std::vector<std::vector<float>>& detections) noexcept
    {
        SA_FAIL_IF(levels_.empty(), StatusCode::InvalidDescription,
                   "YoloxDetectionDecoder::decode_raw called before bind()");

        const float score_threshold =
            options.score_threshold.value_or(default_score_threshold());
        const float suppression_threshold =
            options.suppression_threshold.value_or(default_suppression_threshold());
        const float confidence_floor = options.confidence_floor.value_or(score_threshold);

        {
            SA_ZONE("eval", "decode");
            SA_TRY(Detect::Yolox::decode_yolox(
                SushiRuntime::span<const Detect::Yolox::YoloxLevel>(levels_.data(), levels_.size()),
                batch_size_, classes_, decoded_));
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
        return Detect::select_nms_detections(
            SushiRuntime::span<const float>(decoded_.boxes.data(), decoded_.boxes.size()),
            SushiRuntime::span<const float>(decoded_.scores.data(), decoded_.scores.size()),
            decoded_.shape, config, detections);
    }

    std::string YoloxDetectionDecoder::summary() const
    {
        return SushiLog::format_text("{} levels, {} classes", levels_.size(), classes_);
    }

    std::unique_ptr<DetectionDecoder> make_yolox_detection_decoder()
    {
        return std::make_unique<YoloxDetectionDecoder>();
    }

} // namespace SushiAI::Vision::Inference
