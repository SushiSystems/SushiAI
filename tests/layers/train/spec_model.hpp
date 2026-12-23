/**************************************************************************/
/* spec_model.hpp                                                         */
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
 * @file spec_model.hpp
 * @brief Declares a model built from a model file, with its state on a test's engine.
 * @author Mustafa Garip
 */

#pragma once

#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/steps.hpp>

namespace SushiAI::Test
{
    /** @brief A model file's graph and state. */
    struct SpecModel
    {
        Config::ModelSpec spec;                    /**< The model file. */
        std::unique_ptr<NN::ModelGraph> graph;     /**< Its rows. */
        std::unique_ptr<NN::ModelState> state;     /**< Its parameters and buffers. */
    };

    /** @brief Builds @p spec, declares its state and gives every value a distinct number. */
    inline SpecModel make_spec_model(const Config::ModelSpec& spec, SushiBLAS::Engine& engine)
    {
        NN::NodeRegistry registry;
        SA_EXPECT_OK(NN::register_layers(registry));
        SpecModel made{spec, nullptr, nullptr};
        made.graph = std::make_unique<NN::ModelGraph>(
            require_value(NN::build_model(registry, spec)));
        SA_EXPECT_OK(Train::declare_parameters(*made.graph, spec.input_shape, spec.input_dtype));
        made.state = std::make_unique<NN::ModelState>(
            require_value(NN::ModelState::create(engine, *made.graph)));

        double seed = 1.0;
        for (const NN::StateEntry& entry : made.state->entries())
        {
            std::vector<double> values(static_cast<std::size_t>(entry.shape.num_elements()));
            for (double& value : values)
                value = 0.5 + 0.4 * std::sin(seed++);
            write_tensor(*require_value(made.state->tensor(entry.name)), values);
        }

        return made;
    }

    /** @brief Returns the values of the entry @p name of @p model. */
    inline std::vector<double> entry_values(SpecModel& model, const std::string& name)
    {
        return read_tensor(*require_value(model.state->tensor(name)));
    }
} // namespace SushiAI::Test
