/**************************************************************************/
/* detection_report_yolox.cpp                                             */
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
 * @file detection_report_yolox.cpp
 * @brief Implements the `yolox_detection` report row through YoloxDetectionDecoder.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "The report table".
 */

#include "detection_reports.hpp"

#include <cstddef>
#include <vector>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/detect/detection_row.hpp>
#include <SushiAI/vision/detect/yolox/yolox_task.hpp>
#include <SushiAI/vision/inference/detection.hpp>
#include <SushiAI/vision/inference/host_readback.hpp>
#include <SushiAI/vision/inference/yolox_detection_decoder.hpp>

#include "detection_report.hpp"

namespace SushiAI
{
    namespace Apps
    {
        Status report_yolox_detections(PreparedInference& run)
        {
            const Shape& input = run.model.input_shape;
            SA_TRY(check_input_rank(run, input, "a YOLOX model"));
            SA_TRY_ASSIGN(const Vision::Detect::Yolox::YoloxTask task,
                          Vision::Detect::Yolox::read_yolox_task(run.model.task));

            const float score_threshold =
                run.detection.score_threshold.value_or(task.score_threshold);
            const float suppression_threshold =
                run.detection.suppression_threshold.value_or(task.suppression.threshold);
            const float confidence_floor =
                run.detection.confidence_floor.value_or(Vision::Detect::K_VALIDATION_CONFIDENCE);
            SA_TRY(check_score_floor(run, score_threshold, confidence_floor));

            Vision::Inference::HostReadback readback;
            Vision::Inference::YoloxDetectionDecoder decoder;
            SA_TRY(decoder.bind(
                run.model,
                SushiRuntime::span<const NN::ModelOutputs::Entry>(run.outputs.data(),
                                                                  run.outputs.size()),
                run.step, run.dataset.batch_size(), readback));

            print_inference_header(run, decoder.summary());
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

            return run_detection_report(
                run, plan,
                [&](std::vector<std::vector<float>>& detections) -> Status
                {
                    SA_TRY(readback.refresh());
                    return decoder.decode_raw(options, detections);
                });
        }

    } // namespace Apps
} // namespace SushiAI
