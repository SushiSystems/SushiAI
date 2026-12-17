/**************************************************************************/
/* detection_session.cpp                                                  */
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
 * @file detection_session.cpp
 * @brief Implements DetectionSession.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/inference/detection_session.hpp>

#include <optional>
#include <string>
#include <utility>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/nn/layer_registry.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/profile/profile.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/vision/inference/host_readback.hpp>
#include <SushiAI/vision/inference/image_preprocessor.hpp>
#include <SushiAI/vision/registration/registration.hpp>

namespace SushiAI::Vision::Inference
{
    /** @brief Owns the model graph, weights, compiled step, preprocessor and decoder. */
    struct DetectionSession::Impl
    {
        explicit Impl(ExecutionBackend& backend) : pool(backend.engine())
        {

        }

        std::optional<NN::ModelGraph> graph;
        std::optional<Train::TracedStep> traced;
        std::optional<NN::ModelState> state;
        Graph::TensorPool pool;
        std::unique_ptr<Train::EvaluationStep> step;
        SushiBLAS::Tensor host_input{};
        std::optional<ImagePreprocessor> preprocessor;
        HostReadback readback;
        std::unique_ptr<DetectionDecoder> decoder;
        std::vector<std::vector<float>> raw_detections;
    };

    DetectionSession::DetectionSession(std::unique_ptr<Impl> impl) noexcept
        : impl_(std::move(impl))
    {

    }

    DetectionSession::~DetectionSession() = default;

    Result<std::unique_ptr<DetectionSession>> DetectionSession::create(
        ExecutionBackend& backend, const std::filesystem::path& model_path,
        const std::filesystem::path& weights_path) noexcept
    {
        SA_TRY_ASSIGN(const Config::ModelSpec model_spec, Config::load_model(model_path));

        NN::NodeRegistry nodes;
        SA_TRY(NN::register_layers(nodes));
        SA_TRY(Vision::register_nodes(nodes));

        DetectionDecoderRegistry decoders;
        SA_TRY(register_detection_decoders(decoders));

        return create(backend, nodes, decoders, model_spec, weights_path);
    }

    Result<std::unique_ptr<DetectionSession>> DetectionSession::create(
        ExecutionBackend& backend, const NN::NodeRegistry& nodes,
        const DetectionDecoderRegistry& decoders, const Config::ModelSpec& model_spec,
        const std::filesystem::path& weights_path) noexcept
    {
        SA_FAIL_IF(model_spec.task.is_null(), StatusCode::InvalidDescription,
                   "detection model must declare a task section");
        SA_TRY_ASSIGN(const Config::Value& stated,
                      model_spec.task.at("type", "the task section"));
        SA_TRY_ASSIGN(const std::string& task_type, stated.as_string("the task type"));

        SA_TRY_ASSIGN(ImagePreprocessor preprocessor, ImagePreprocessor::from_model(model_spec));
        SA_TRY_ASSIGN(std::unique_ptr<DetectionDecoder> decoder, decoders.create(task_type));

        SA_TRY_ASSIGN(std::unique_ptr<Impl> impl,
                      Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
                      {
                          return std::make_unique<Impl>(backend);
                      }));

        SA_TRY_ASSIGN(NN::ModelGraph model_graph, NN::build_model(nodes, model_spec));
        impl->graph.emplace(std::move(model_graph));

        SA_TRY_ASSIGN(const Shape batch_shape, Train::batch_shape(1, model_spec.input_shape));
        Train::GraphOptions graph_options;
        graph_options.dtype = model_spec.input_dtype;
        graph_options.fold_batch_norms = true;
        SA_TRY_ASSIGN(Train::TracedStep traced,
                      Train::build_evaluation_graph(*impl->graph, batch_shape, graph_options));
        impl->traced.emplace(std::move(traced));

        SA_TRY_ASSIGN(NN::ModelState state, NN::ModelState::create(backend.engine(), *impl->graph));
        impl->state.emplace(std::move(state));

        {
            SA_ZONE("io", "checkpoint");
            SA_TRY(IO::load_checkpoint(weights_path, *impl->state));
        }

        SA_TRY(NN::apply_norm_folds(*impl->state, impl->traced->folds.folds()));

        SA_TRY_ASSIGN(impl->step, Train::EvaluationStep::make(backend, *impl->traced, *impl->state,
                                                              impl->pool));
        SA_TRY_ASSIGN(impl->host_input,
                      allocate_tensor(backend.engine(), batch_shape, model_spec.input_dtype,
                                      TensorAccess::Host));

        const std::vector<NN::ModelOutputs::Entry>& published = impl->traced->outputs.all();
        SA_TRY(decoder->bind(model_spec,
                             SushiRuntime::span<const NN::ModelOutputs::Entry>(published.data(),
                                                                               published.size()),
                             *impl->step, 1, impl->readback));

        impl->preprocessor.emplace(std::move(preprocessor));
        impl->decoder = std::move(decoder);

        return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<DetectionSession>(new DetectionSession(std::move(impl)));
        });
    }

    Status DetectionSession::detect(const FrameView& frame, const DetectOptions& options,
                                    std::vector<Detection>& out) noexcept
    {
        Imaging::FitTransform transform;
        {
            SA_ZONE("host", "preprocess");
            SushiRuntime::span<float> host_span(
                impl_->host_input.data_as<float>(),
                static_cast<std::size_t>(impl_->host_input.num_elements));
            SA_TRY_ASSIGN(transform, impl_->preprocessor->preprocess(frame, host_span));
        }

        SA_TRY(impl_->step->run(impl_->host_input));

        {
            SA_ZONE("copy", "output");
            SA_TRY(impl_->readback.refresh());
        }

        SA_TRY(impl_->decoder->decode_raw(options, impl_->raw_detections));

        const float score_threshold =
            options.score_threshold.value_or(impl_->decoder->default_score_threshold());
        if (impl_->raw_detections.empty())
        {
            out.clear();
            return Status();
        }

        const std::vector<float>& first_image = impl_->raw_detections.front();
        map_and_filter_detections(
            SushiRuntime::span<const float>(first_image.data(), first_image.size()), transform,
            score_threshold, options.max_detections, out);
        return Status();
    }

    std::size_t DetectionSession::compile_count() const noexcept
    {
        return impl_->step->step().compile_count();
    }

    Imaging::ImageSize DetectionSession::input_size() const noexcept
    {
        return impl_->preprocessor->target_size();
    }

    float DetectionSession::default_score_threshold() const noexcept
    {
        return impl_->decoder->default_score_threshold();
    }

    float DetectionSession::default_suppression_threshold() const noexcept
    {
        return impl_->decoder->default_suppression_threshold();
    }

} // namespace SushiAI::Vision::Inference
