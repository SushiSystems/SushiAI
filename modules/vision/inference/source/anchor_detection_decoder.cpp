/**************************************************************************/
/* anchor_detection_decoder.cpp                                           */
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
 * @file anchor_detection_decoder.cpp
 * @brief Implements AnchorDetectionDecoder.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/inference/anchor_detection_decoder.hpp>

#include <utility>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/profile/profile.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/detect/anchor/head_options.hpp>
#include <SushiAI/vision/detect/box_format.hpp>
#include <SushiAI/vision/detect/detections_nms.hpp>

#include "anchor_output_stage.hpp"
#include "decoded_outputs.hpp"

namespace SushiAI::Vision::Inference
{
    namespace
    {
        /** @brief Returns the task of @p model, its input and every head checked. */
        [[nodiscard]] Result<Detect::Anchor::AnchorTask> read_task(const Config::ModelSpec& model)
        {
            SA_FAIL_IF(model.input_shape.rank() != 3, StatusCode::InvalidDescription,
                       "anchor detection requires a rank-3 [H, W, C] input shape; got {}",
                       model.input_shape.to_string());
            SA_TRY_ASSIGN(Detect::Anchor::AnchorTask task,
                          Detect::Anchor::read_anchor_task(model.task));
            for (std::size_t k = 0; k < task.heads.size(); ++k)
            {
                SA_TRY(Detect::Anchor::validate_head(task.heads[k].options, task.layout,
                                                     static_cast<std::int64_t>(k)));
            }
            return std::move(task);
        }
    } // namespace

    Result<std::unique_ptr<Train::OutputStage>> AnchorDetectionDecoder::make_output_stage(
        const Config::ModelSpec& model) const noexcept
    {
        SA_TRY_ASSIGN(Detect::Anchor::AnchorTask task, read_task(model));
        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<Train::OutputStage>(
                std::make_unique<Detail::AnchorOutputStage>(std::move(task), model.input_shape));
        });
    }

    Result<AnchorDetectionDecoder::BoundSlot> AnchorDetectionDecoder::bind_slot(
        const Train::EvaluationStep& step, const std::string& output, std::size_t slot,
        HostReadback& readback)
    {
        SA_TRY_ASSIGN(const SushiBLAS::Tensor* const boxes,
                      step.output(Detail::decoded_name(output, slot, Detail::K_DECODED_BOXES)));
        SA_TRY_ASSIGN(const SushiBLAS::Tensor* const scores,
                      step.output(Detail::decoded_name(output, slot, Detail::K_DECODED_SCORES)));
        SA_TRY_ASSIGN(const SushiBLAS::Tensor* const best,
                      step.output(Detail::decoded_name(output, slot, Detail::K_DECODED_BEST)));

        BoundSlot bound;
        SA_TRY_ASSIGN(bound.boxes, readback.bind(*boxes));
        SA_TRY_ASSIGN(bound.scores, readback.bind(*scores));
        SA_TRY_ASSIGN(bound.best, readback.bind(*best));
        return bound;
    }

    Status AnchorDetectionDecoder::bind(
        const Config::ModelSpec& model,
        SushiRuntime::span<const NN::ModelOutputs::Entry> /*outputs*/,
        const Train::EvaluationStep& step, std::int64_t batch_size,
        HostReadback& readback) noexcept
    {
        SA_FAIL_IF(batch_size < 1, StatusCode::InvalidDescription,
                   "anchor detection batch size must be positive; got {}", batch_size);
        SA_TRY_ASSIGN(Detect::Anchor::AnchorTask parsed, read_task(model));

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
        {
            const auto images = static_cast<std::size_t>(batch_size);
            const auto classes = static_cast<std::size_t>(parsed.num_classes);
            std::vector<std::vector<BoundSlot>> heads(parsed.heads.size());
            for (std::size_t k = 0; k < heads.size(); ++k)
            {
                const std::string& output = parsed.heads[k].output;
                for (std::size_t slot = 0; slot < parsed.layout.head_anchors[k].size(); ++slot)
                {
                    SA_TRY_ASSIGN(const BoundSlot bound, bind_slot(step, output, slot, readback));
                    SA_FAIL_IF(bound.best.size() % images != 0
                                   || bound.scores.size() != bound.best.size() * classes,
                               StatusCode::InvalidDescription,
                               "anchor head {} output '{}' decodes {} rows and {} scores; expected "
                               "{} images of {} classes",
                               k, output, bound.best.size(), bound.scores.size(), images, classes);
                    heads[k].push_back(bound);
                }
            }

            task_ = std::move(parsed);
            batch_size_ = images;
            heads_ = std::move(heads);
            return Status();
        });
    }

    void AnchorDetectionDecoder::collect_head(const std::vector<BoundSlot>& slots,
                                              std::size_t image, float floor)
    {
        const auto classes = static_cast<std::size_t>(task_.num_classes);
        const std::size_t cells = slots.front().best.size() / batch_size_;
        for (std::size_t row = image * cells; row < (image + 1) * cells; ++row)
        {
            for (const BoundSlot& slot : slots)
            {
                // A best score that is no number still has the other classes looked at.
                if (slot.best[row] <= floor)
                    continue;

                const float* const box = slot.boxes.data() + row * Detect::K_BOX_VALUES;
                const float* const scores = slot.scores.data() + row * classes;
                for (std::size_t label = 0; label < classes; ++label)
                {
                    if (!(scores[label] > floor))
                        continue;

                    rows_.boxes.insert(rows_.boxes.end(), box, box + Detect::K_BOX_VALUES);
                    rows_.scores.push_back(scores[label]);
                    rows_.classes.push_back(static_cast<std::int64_t>(label));
                }
            }
        }
    }

    Status AnchorDetectionDecoder::decode_raw(
        const DetectOptions& options, std::vector<std::vector<float>>& detections) noexcept
    {
        SA_FAIL_IF(heads_.empty(), StatusCode::InvalidDescription,
                   "AnchorDetectionDecoder::decode_raw called before bind()");

        const float score_threshold =
            options.score_threshold.value_or(default_score_threshold());
        const float suppression_threshold =
            options.suppression_threshold.value_or(default_suppression_threshold());
        const float confidence_floor = options.confidence_floor.value_or(score_threshold);

        {
            SA_ZONE("eval", "decode");
            rows_.counts.assign(batch_size_, 0);
            rows_.boxes.clear();
            rows_.scores.clear();
            rows_.classes.clear();
            for (std::size_t image = 0; image < batch_size_; ++image)
            {
                const std::size_t before = rows_.scores.size();
                for (const std::vector<BoundSlot>& slots : heads_)
                    collect_head(slots, image, confidence_floor);
                rows_.counts[image] = static_cast<std::int64_t>(rows_.scores.size() - before);
            }
        }

        Detect::NMSConfig config;
        config.confidence_threshold = confidence_floor;
        config.iou_threshold = suppression_threshold;
        config.class_mode = options.class_mode.value_or(Detect::ClassMode::ClassAware);
        config.max_detections =
            options.max_detections > 0 ? options.max_detections : Detect::K_MAX_DETECTIONS;
        config.criterion = task_.criterion;
        config.distance_exponent = task_.distance_exponent;

        SA_ZONE("eval", "nms");
        return Detect::select_nms_detections(rows_, config, detections);
    }

    std::string AnchorDetectionDecoder::summary() const
    {
        return SushiLog::format_text("{} heads, {} classes", heads_.size(), task_.num_classes);
    }

    std::unique_ptr<DetectionDecoder> make_anchor_detection_decoder()
    {
        return std::make_unique<AnchorDetectionDecoder>();
    }

} // namespace SushiAI::Vision::Inference
