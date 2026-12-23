/**************************************************************************/
/* adapter_merge.cpp                                                      */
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
 * @file adapter_merge.cpp
 * @brief Implements the merge of adapters into a plain weight file.
 * @author Mustafa Garip
 */

#include "adapter_merge.hpp"
#include "quantization_setup.hpp"

#include <system_error>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/io/adapter_checkpoint.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/adapter_rules.hpp>
#include <SushiAI/train/steps.hpp>

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Builds the model with its adapters and declares their parameters. */
            [[nodiscard]] Result<NN::ModelGraph> build_adapted(const AdapterMergeRequest& request,
                                                               const Registries& registries)
            {
                SA_TRY_ASSIGN(const Config::TrainSpec spec,
                              Config::load_train(request.training));
                SA_FAIL_IF(spec.adapters.is_null() && spec.quantization.is_null(),
                           StatusCode::InvalidDescription,
                           "'{}' states neither 'adapters' nor 'quantization' to merge",
                           request.training.string());
                SA_TRY_ASSIGN(const Config::ModelSpec model_spec,
                              Config::load_model(request.model));
                SA_TRY_ASSIGN(NN::ModelGraph model,
                              NN::build_model(registries.nodes, model_spec));
                if (!spec.adapters.is_null())
                {
                    SA_TRY_ASSIGN(const Train::AdapterPlan plan,
                                  Train::read_adapter_plan(spec.adapters, "the adapters block"));
                    SA_TRY(Train::attach_adapters(model, plan));
                }
                SA_TRY(attach_stated_quantization(model, spec));

                SA_TRY(Train::declare_parameters(model, model_spec.input_shape,
                                                 model_spec.input_dtype));
                return std::move(model);
            }

            /** @brief Loads, merges and writes on a host backend. */
            [[nodiscard]] Result<AdapterMergeReport> merge_on_host(
                const AdapterMergeRequest& request, NN::ModelGraph& model)
            {
                HostExecutionBackend backend;
                SA_TRY_ASSIGN(NN::ModelState state,
                              NN::ModelState::create(backend.engine(), model));
                SA_TRY(IO::load_checkpoint(request.weights, state));
                const std::filesystem::path& adapter =
                    request.adapter.empty() ? request.weights : request.adapter;
                SA_TRY(IO::load_adapter_checkpoint(adapter, state));
                SA_TRY(IO::merge_adapters(model, state));
                SA_TRY(IO::save_base_checkpoint(request.output, state));

                AdapterMergeReport report;
                for (const NN::StateEntry& entry : state.entries())
                    report.records += entry.adapter ? 0 : 1;

                return report;
            }
        } // namespace

        Result<AdapterMergeReport> merge_adapter_weights(const AdapterMergeRequest& request,
                                                         const Registries& registries)
        {
            std::error_code ignored;
            SA_FAIL_IF(request.existing == IO::ExistingFiles::Refuse &&
                           std::filesystem::exists(request.output, ignored),
                       StatusCode::InvalidDescription,
                       "'{}' exists; pass --force to replace it", request.output.string());
            SA_TRY_ASSIGN(NN::ModelGraph model, build_adapted(request, registries));

            // The host engine throws when it cannot be allocated; the guard returns a status.
            return SushiAI::Detail::guard_value(
                SushiAI::Detail::SeamPhase::Allocate,
                [&]() -> Result<AdapterMergeReport> { return merge_on_host(request, model); });
        }

    } // namespace Apps
} // namespace SushiAI
