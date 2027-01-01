/**************************************************************************/
/* inference_program.cpp                                                  */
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
 * @file inference_program.cpp
 * @brief Defines the assembly `sushiai inference` runs once it holds the parsed files.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "inference_program.hpp".
 */

#include "inference_program.hpp"

#include <iostream>
#include <memory>
#include <string>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiLog/text/text_format.hpp>
#include "classification_report.hpp"
#include "inference_preparation.hpp"
#include "inference_run.hpp"
#include "registries.hpp"

namespace SushiAI
{
    namespace Apps
    {
        Status run_inference_file(const std::filesystem::path& model_path,
                                  const std::filesystem::path& checkpoint_path,
                                  const Config::ModelSpec& model_spec,
                                  const Config::DataSpec& data_spec, ExecutionBackend& backend,
                                  const Config::DetectionSettings& detection,
                                  Comparison comparison,
                                  const std::optional<std::filesystem::path>& calibrated,
                                  const InferenceHooks& hooks,
                                  const std::optional<AugmentedViews>& views,
                                  const Graph::PrecisionPolicy* precision)
        {
            SA_TRY_ASSIGN(const Registries registries, compose_registries());

            const InferenceRequest request{
                model_path, checkpoint_path, model_spec, data_spec, detection, comparison, hooks,
                views, precision,
            };
            SA_TRY_ASSIGN(const std::unique_ptr<InferenceBuild> build,
                          prepare_inference(registries, backend, request));
            PreparedInference& prepared = build->prepared();
            Train::EvaluationStep& step = prepared.step;

            if (!model_spec.task.is_null())
            {
                SA_TRY_ASSIGN(const Config::Value& stated,
                              model_spec.task.at("type", "the task section"));
                SA_TRY_ASSIGN(const std::string& task, stated.as_string("the task type"));
                SA_FAIL_IF(calibrated.has_value(), StatusCode::InvalidDescription,
                           "calibration fits a classifier, and '{}' has the task '{}'",
                           model_path.string(), task);
                SA_TRY(report_inference(registries.inferences, task, prepared));
            }
            else
            {
                SA_TRY(report_classes(prepared, prepared.outputs.front().first, calibrated,
                                      registries.view_scoring));
            }

            std::cout << SushiLog::format_text("\ncompiles: {}\n", step.step().compile_count());
            if (step.step().compile_count() != 1)
                std::cerr << "The step must be compiled exactly once.\n";

            SA_FAIL_IF(step.step().compile_count() != 1, StatusCode::InvalidDescription,
                       "the step was compiled {} times", step.step().compile_count());

            return Status();
        }
    } // namespace Apps
} // namespace SushiAI
