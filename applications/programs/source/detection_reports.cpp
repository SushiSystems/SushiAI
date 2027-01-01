/**************************************************************************/
/* detection_reports.cpp                                                  */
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

/**
 * @file detection_reports.cpp
 * @brief Implements the three detection report rows over one decoder-driven report.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "The report table".
 */

#include "detection_reports.hpp"

#include <cstddef>
#include <memory>
#include <string_view>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/detect/detection_row.hpp>
#include <SushiAI/vision/inference/anchor_detection_decoder.hpp>
#include <SushiAI/vision/inference/detection.hpp>
#include <SushiAI/vision/inference/free_detection_decoder.hpp>
#include <SushiAI/vision/inference/host_readback.hpp>
#include <SushiAI/vision/inference/yolox_detection_decoder.hpp>

#include "detection_report.hpp"
#include "vision_views.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /**
             * @brief Binds a decoder of @p make to @p run, then lists its detections per image.
             * @param model_kind The kind of model with its article, as a refusal names it.
             * @return Success; InvalidDescription for an input that is not height, width,
             *         depth or a score threshold below the floor, and any later failure.
             */
            [[nodiscard]] Status report_detections(PreparedInference& run,
                                                   std::string_view model_kind,
                                                   const DecoderMaker& make)
            {
                const Shape& input = run.model.input_shape;
                SA_TRY(check_input_rank(run, input, model_kind));

                Vision::Inference::HostReadback readback(run.backend);
                const std::unique_ptr<Vision::Inference::DetectionDecoder> decoder = make();
                SA_TRY(decoder->bind(
                    run.model,
                    SushiRuntime::span<const NN::ModelOutputs::Entry>(run.outputs.data(),
                                                                      run.outputs.size()),
                    run.step, run.dataset.batch_size(), readback));

                const float score_threshold =
                    run.detection.score_threshold.value_or(decoder->default_score_threshold());
                const float suppression_threshold = run.detection.suppression_threshold.value_or(
                    decoder->default_suppression_threshold());
                const float confidence_floor = run.detection.confidence_floor.value_or(
                    Vision::Detect::K_VALIDATION_CONFIDENCE);
                SA_TRY(check_score_floor(run, score_threshold, confidence_floor));

                print_inference_header(run, decoder->summary());
                print_detection_legend(score_threshold, suppression_threshold,
                                       describe_box_frame(run, input));

                Vision::Inference::DetectOptions options;
                options.score_threshold = score_threshold;
                options.suppression_threshold = suppression_threshold;
                options.confidence_floor = confidence_floor;

                DetectionReportPlan plan;
                plan.images = static_cast<std::size_t>(run.dataset.batch_size());
                plan.score_threshold = score_threshold;
                plan.confidence_floor = confidence_floor;
                plan.map_to_source = true;

                SA_TRY_ASSIGN(const DecodeDetections decode,
                              make_detection_call(run, *decoder, readback, make, options));

                return run_detection_report(run, plan, decode);
            }
        } // namespace

        Result<std::unique_ptr<Train::OutputStage>> make_anchor_detection_stage(
            const Config::ModelSpec& model)
        {
            return Vision::Inference::make_anchor_detection_decoder()->make_output_stage(model);
        }

        Result<std::unique_ptr<Train::OutputStage>> make_free_detection_stage(
            const Config::ModelSpec& model)
        {
            return Vision::Inference::make_free_detection_decoder()->make_output_stage(model);
        }

        Result<std::unique_ptr<Train::OutputStage>> make_yolox_detection_stage(
            const Config::ModelSpec& model)
        {
            return Vision::Inference::make_yolox_detection_decoder()->make_output_stage(model);
        }

        Status report_anchor_detections(PreparedInference& run)
        {
            return report_detections(run, "an anchor model",
                                     &Vision::Inference::make_anchor_detection_decoder);
        }

        Status report_free_detections(PreparedInference& run)
        {
            return report_detections(run, "an anchor-free model",
                                     &Vision::Inference::make_free_detection_decoder);
        }

        Status report_yolox_detections(PreparedInference& run)
        {
            return report_detections(run, "a YOLOX model",
                                     &Vision::Inference::make_yolox_detection_decoder);
        }

    } // namespace Apps
} // namespace SushiAI
