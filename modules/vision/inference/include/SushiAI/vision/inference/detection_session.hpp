/**************************************************************************/
/* detection_session.hpp                                                  */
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
 * @file detection_session.hpp
 * @brief Declares DetectionSession for compiled single-frame object detection.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <vector>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/inference/detection.hpp>
#include <SushiAI/vision/inference/detection_decoder_registry.hpp>
#include <SushiAI/vision/inference/frame_view.hpp>

namespace SushiAI::Graph
{
    class PrecisionPolicy;
}

namespace SushiAI::Vision::Inference
{
    /**
     * @brief Owns a compiled detection model and runs single-frame inference without datasets or
     *        image file codecs.
     */
    class DetectionSession final
    {
        public:
            /**
             * @brief Loads @p model_path and @p weights_path using the default core + vision node
             *        and decoder registries, and compiles the batch-1 evaluation step once.
             * @param backend Must outlive the returned session.
             * @param precision Read during the call; null computes in the model file's type.
             */
            [[nodiscard]] static Result<std::unique_ptr<DetectionSession>> create(
                ExecutionBackend& backend, const std::filesystem::path& model_path,
                const std::filesystem::path& weights_path,
                const Graph::PrecisionPolicy* precision = nullptr) noexcept;

            /**
             * @brief Builds a detection session from caller-supplied registries and a parsed spec.
             * @param backend Must outlive the returned session.
             * @param precision Read during the call; null computes in the model file's type.
             */
            [[nodiscard]] static Result<std::unique_ptr<DetectionSession>> create(
                ExecutionBackend& backend, const NN::NodeRegistry& nodes,
                const DetectionDecoderRegistry& decoders, const Config::ModelSpec& model_spec,
                const std::filesystem::path& weights_path,
                const Graph::PrecisionPolicy* precision = nullptr) noexcept;

            /** @brief Deleted: a compiled session is not copied. */
            DetectionSession(const DetectionSession&) = delete;

            /** @brief Deleted: a compiled session is not copied. */
            DetectionSession& operator=(const DetectionSession&) = delete;

            /** @brief Releases the compiled step, tensor pool and state. */
            ~DetectionSession();

            /**
             * @brief Preprocesses @p frame, runs the compiled step, decodes and maps detections to
             *        clipped source-frame pixel coordinates.
             * @param out Cleared and populated in descending score order.
             */
            [[nodiscard]] Status detect(const FrameView& frame, const DetectOptions& options,
                                        std::vector<Detection>& out) noexcept;

            /** @brief Returns how many times the underlying CompiledStep was compiled. */
            [[nodiscard]] std::size_t compile_count() const noexcept;

            /** @brief Returns the model's expected `[height, width]` input size. */
            [[nodiscard]] Imaging::ImageSize input_size() const noexcept;

            /** @brief Returns the model task's default detection score threshold. */
            [[nodiscard]] float default_score_threshold() const noexcept;

            /** @brief Returns the model task's default suppression threshold. */
            [[nodiscard]] float default_suppression_threshold() const noexcept;

        private:
            struct Impl;

            /** @brief Takes ownership of the constructed implementation state. */
            explicit DetectionSession(std::unique_ptr<Impl> impl) noexcept;

            std::unique_ptr<Impl> impl_; /**< Owns graph, state, pool, step and decoder. */
    };

} // namespace SushiAI::Vision::Inference
