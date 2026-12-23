/**************************************************************************/
/* vision_views.hpp                                                       */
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
 * @file vision_views.hpp
 * @brief Declares how the vision reports of `sushiai inference` run the views of `--tta`.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "Augmented views".
 */

#pragma once

#include <functional>
#include <memory>
#include <string_view>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/vision/inference/detection.hpp>
#include <SushiAI/vision/inference/detection_decoder.hpp>
#include <SushiAI/vision/inference/host_readback.hpp>

#include "detection_report.hpp"
#include "inference_run.hpp"

namespace SushiAI
{
    namespace Apps
    {
        /** @brief Makes a decoder of the family a report reads, for one view. */
        using DecoderMaker =
            std::function<std::unique_ptr<Vision::Inference::DetectionDecoder>()>;

        /**
         * @brief Returns what turns a batch into boxes: the step of @p run, or its views merged
         *        by weighted box fusion.
         * @param bound Decodes the step of @p run; it and @p readback outlive the call.
         * @param make Makes the decoder of each view.
         * @return InvalidDescription for views with no built model, or a view's failure.
         */
        [[nodiscard]] Result<DecodeDetections> make_detection_call(
            PreparedInference& run, Vision::Inference::DetectionDecoder& bound,
            Vision::Inference::HostReadback& readback, const DecoderMaker& make,
            const Vision::Inference::DetectOptions& options);

        /**
         * @brief Returns the probabilities of @p output averaged over the views of @p run; the
         *        ViewScoringFactory of a build with vision.
         * @pre @p run holds views.
         */
        [[nodiscard]] Result<BatchScores> make_view_scoring(PreparedInference& run,
                                                            std::string_view output,
                                                            bool publishes_probabilities);

    } // namespace Apps
} // namespace SushiAI
