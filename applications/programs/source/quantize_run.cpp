/**************************************************************************/
/* quantize_run.cpp                                                       */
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
 * @file quantize_run.cpp
 * @brief Reads, calibrates and writes the checkpoint of `sushiai quantize`.
 * @author Mustafa Garip
 */

#include "quantize_run.hpp"

#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include <SushiAI/config/data_adapt.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/data/dataset_registry.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/steps.hpp>

#include "command_line.hpp"
#include "training_setup.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Calibrates and writes; quantize_model() guards the engine's throws. */
            [[nodiscard]] Result<QuantizeReport> quantize(const QuantizeRequest& request,
                                                          const Registries& registries,
                                                          ExecutionBackend& backend)
            {
                std::error_code ignored;
                SA_FAIL_IF(request.existing == IO::ExistingFiles::Refuse &&
                               std::filesystem::exists(request.output, ignored),
                           StatusCode::InvalidDescription,
                           "'{}' exists; pass --force to replace it", request.output.string());

                SA_TRY_ASSIGN(const Config::TrainSpec spec,
                              Config::load_train(request.training));
                SA_FAIL_IF(spec.quantization.is_null(), StatusCode::InvalidDescription,
                           "'{}' states no \"quantization\" block; an empty one takes every "
                           "default",
                           request.training.string());

                SA_TRY_ASSIGN(const Config::ModelSpec model_spec,
                              Config::load_model(request.model));
                SA_TRY_ASSIGN(const Config::Value data_block,
                              Config::adapt_data_to_model(spec.data.attributes, model_spec,
                                                          request.model.string()));
                SA_TRY_ASSIGN(const std::unique_ptr<Data::Dataset> dataset,
                              Data::make_dataset(registries.datasets, backend.engine(),
                                                 spec.data.type, data_block, "the data block"));
                const Shape sample = dataset->sample_shape();
                SA_TRY(check_input_shape(request.model.string(), model_spec.input_shape,
                                         dataset->name(), sample));

                SA_TRY_ASSIGN(NN::ModelGraph model,
                              NN::build_model(registries.nodes, model_spec));
                SA_TRY(attach_stated_quantization(model, spec));
                SA_TRY(Train::declare_parameters(model, sample, model_spec.input_dtype));
                SA_TRY_ASSIGN(NN::ModelState state,
                              NN::ModelState::create(backend.engine(), model));
                SA_TRY(IO::load_checkpoint(request.weights, state));

                SA_TRY_ASSIGN(const Shape batch,
                              Train::batch_shape(dataset->batch_size(), sample));
                const CalibrationSource source{model, state, *dataset, batch,
                                               model_spec.input_dtype};
                QuantizeReport report;
                report.output = request.output;
                SA_TRY_ASSIGN(report.scales, calibrate_scales(backend, spec, source));
                SA_TRY(IO::save_checkpoint(request.output, state));
                return std::move(report);
            }

            /** @brief Lists the flags of `sushiai quantize`. */
            constexpr FlagRule K_FLAGS[] = {
                {"--force", {}, {}},
                {"--training", {}, "value"},
                {"--output", {}, "value"},
            };
        } // namespace

        Result<QuantizeRequest> read_quantize_request(
            SushiRuntime::span<const std::string_view> arguments)
        {
            const CommandSyntax syntax{"quantize", K_QUANTIZE_USAGE_LINE, K_FLAGS};
            SA_TRY_ASSIGN(const std::vector<CommandWord> words,
                          read_command_line(arguments, syntax));
            QuantizeRequest request;
            std::size_t files = 0;
            for (const CommandWord& word : words)
            {
                if (word.flag == "--force")
                    request.existing = IO::ExistingFiles::Replace;
                else if (word.flag == "--training")
                    request.training = word.text;
                else if (word.flag == "--output")
                    request.output = word.text;
                else
                {
                    SA_FAIL_IF(files == 2, StatusCode::InvalidDescription,
                               "'{}' is one file too many; {}", word.text, K_QUANTIZE_USAGE_LINE);
                    (files++ == 0 ? request.model : request.weights) = word.text;
                }
            }

            SA_FAIL_IF(files != 2 || request.training.empty() || request.output.empty(),
                       StatusCode::InvalidDescription, "{}", K_QUANTIZE_USAGE_LINE);
            return std::move(request);
        }

        Result<QuantizeReport> quantize_model(const QuantizeRequest& request,
                                              const Registries& registries,
                                              ExecutionBackend& backend)
        {
            return SushiAI::Detail::guard_value(
                SushiAI::Detail::SeamPhase::Allocate, [&]() -> Result<QuantizeReport>
            {
                return quantize(request, registries, backend);
            });
        }
    } // namespace Apps
} // namespace SushiAI
