/**************************************************************************/
/* step_image_runner.hpp                                                  */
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
 * @file step_image_runner.hpp
 * @brief Declares the compiled forward pass of a model at one input size.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#pragma once

#include <memory>
#include <optional>
#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/train/steps.hpp>

namespace SushiAI
{
    namespace Vision::Inference::Detail
    {
        /** @brief Feeds host images to a model compiled at one input size. */
        class StepImageRunner final
        {
            public:
                /**
                 * @brief Traces the forward graph of @p graph over batches shaped @p batch.
                 * @return The runner, not yet compiled, or the failure of the trace.
                 */
                [[nodiscard]] static Result<std::unique_ptr<StepImageRunner>> trace(
                    ExecutionBackend& backend, NN::ModelGraph& graph, const Shape& batch,
                    const Train::GraphOptions& options);

                /** @brief Applies the normalisation folds of the trace to the loaded @p state. */
                [[nodiscard]] Status apply_folds(NN::ModelState& state) const;

                /**
                 * @brief Compiles the traced graph over @p state and allocates the host input.
                 * @pre @p state outlives the runner.
                 */
                [[nodiscard]] Status compile(const NN::ModelState& state);

                /**
                 * @brief Returns the host input, [batch, height, width, channels].
                 * @pre compile() succeeded on a float32 graph.
                 */
                [[nodiscard]] SushiRuntime::span<float> input() noexcept;

                /** @brief Runs the step over what input() holds. */
                [[nodiscard]] Status run();

                /** @brief Copies @p images into input() and runs the step. */
                [[nodiscard]] Status run(SushiRuntime::span<const float> images);

                /** @brief Returns what the model publishes at this size. */
                [[nodiscard]] const std::vector<NN::ModelOutputs::Entry>& outputs() const noexcept;

                /** @brief Returns the compiled step, for its outputs. */
                [[nodiscard]] const Train::EvaluationStep& step() const noexcept;

            private:
                /** @brief Builds the pool on the engine of @p backend; trace() fills the rest. */
                StepImageRunner(ExecutionBackend& backend, const Shape& batch, DType dtype);

                /// @brief The backend the step runs on.
                ExecutionBackend& backend_;

                /// @brief The shape of one batch of images.
                Shape batch_;

                /// @brief The dtype of the images.
                DType dtype_;

                /// @brief The forward graph at this size.
                std::optional<Train::TracedStep> traced_;

                /// @brief The pool that holds the tensors of the graph.
                Graph::TensorPool pool_;

                /// @brief The compiled forward pass.
                std::unique_ptr<Train::EvaluationStep> step_;

                /// @brief The host tensor the images are copied into.
                SushiBLAS::Tensor input_{};
        };

    } // namespace Vision::Inference::Detail
} // namespace SushiAI
