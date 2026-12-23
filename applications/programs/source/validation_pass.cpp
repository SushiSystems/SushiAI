/**************************************************************************/
/* validation_pass.cpp                                                    */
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
 * @file validation_pass.cpp
 * @brief Implements ValidationPass and the dataset every form of it reads.
 * @author Mustafa Garip
 */

#include "validation_pass.hpp"

#include <SushiAI/config/data_adapt.hpp>
#include <SushiAI/data/dataset_registry.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/evaluation_weights.hpp>
#include <SushiAI/shape/shape.hpp>

#include "registries.hpp"
#include "training_setup.hpp"

namespace SushiAI
{
    namespace Apps
    {
        ValidationPass::ValidationPass(const ValidationContext& context) noexcept
            : backend_(&context.backend),
              weights_(context.weights),
              every_epochs_(context.spec.validation->every_epochs)
        {

        }

        bool ValidationPass::is_due(std::int64_t epoch) const noexcept
        {
            return epoch % every_epochs_ == 0;
        }

        Result<Train::Metrics> ValidationPass::run()
        {
            Train::Metrics measured;
            SA_TRY(Optim::with_evaluation_weights(weights_, *backend_, [&]() -> Status
            {
                SA_TRY_ASSIGN(measured, measure());
                return Status();
            }));

            return measured;
        }

        Result<std::unique_ptr<Data::Dataset>> make_validation_dataset(
            const ValidationContext& context)
        {
            const Config::ValidationSpec& validation = *context.spec.validation;

            SA_TRY_ASSIGN(const Config::Value data_block,
                          Config::adapt_data_to_model(validation.data.attributes,
                                                      context.model_spec,
                                                      context.spec.model_path.string()));
            SA_TRY_ASSIGN(std::unique_ptr<Data::Dataset> dataset,
                          Data::make_dataset(context.registries.datasets,
                                             context.backend.engine(), validation.data.type,
                                             data_block, "the data block of 'validation'"));

            SA_TRY(check_input_shape(context.spec.model_path.string(),
                                     context.model_spec.input_shape, dataset->name(),
                                     dataset->sample_shape()));

            return std::move(dataset);
        }
    } // namespace Apps
} // namespace SushiAI
