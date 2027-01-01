/**************************************************************************/
/* decoded_ports.hpp                                                      */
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
 * @file decoded_ports.hpp
 * @brief Declares a model whose outputs are given values and the decode of one batch of them.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/model_outputs.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/train/output_stage.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/vision/inference/detection_decoder.hpp>
#include <SushiAI/vision/inference/host_readback.hpp>
#include <tolerance.hpp>

namespace SushiAI
{
    namespace Test
    {
        /** @brief Names an output of a PortModel and its extents. */
        struct Port
        {
            std::string name;     /**< The name the output is published under. */
            std::int64_t height;  /**< Rows of the grid. */
            std::int64_t width;   /**< Columns of the grid. */
            std::int64_t entries; /**< Values of a cell. */

            /** @brief Returns the values of one image. */
            [[nodiscard]] std::int64_t count() const noexcept
            {
                return height * width * entries;
            }
        };

        /** @brief Publishes its `[batch, values]` input cut into ports, one behind the other. */
        class PortModel final
        {
            public:
                /** @brief Takes the ports in the order their values follow each other. */
                explicit PortModel(std::vector<Port> ports) : ports_(std::move(ports))
                {

                }

                /** @brief Lists no parameter. */
                static constexpr auto fields() noexcept
                {
                    return std::tuple<>{};
                }

                /** @brief Returns the values of one image over every port. */
                [[nodiscard]] std::int64_t values() const noexcept
                {
                    std::int64_t total = 0;
                    for (const Port& port : ports_)
                        total += port.count();
                    return total;
                }

                /** @brief Publishes each port as `[batch, height, width, entries]`. */
                [[nodiscard]] Result<NN::ModelOutputs> trace(const NN::Trace& trace,
                                                             Graph::ValueID input)
                {
                    const Graph::GraphBuilder& builder = trace.builder();
                    const std::int64_t batch = builder.graph().value(input).shape[0];
                    SA_TRY_ASSIGN(const Graph::ValueID line,
                                  builder.reshape(input, Shape{batch, 1, 1, values()}));

                    NN::ModelOutputs outputs;
                    std::int64_t first = 0;
                    for (const Port& port : ports_)
                    {
                        SA_TRY_ASSIGN(const Graph::ValueID part,
                                      builder.slice_channels(line, first, port.count()));
                        SA_TRY_ASSIGN(const Graph::ValueID grid,
                                      builder.reshape(part, Shape{batch, port.height, port.width,
                                                                  port.entries}));
                        SA_TRY(outputs.add(port.name, grid));
                        first += port.count();
                    }
                    return std::move(outputs);
                }

            private:
                /// @brief The ports in the order of their values.
                std::vector<Port> ports_;
        };

        /** @brief Returns the model file of an input of @p shape whose task section is @p task. */
        [[nodiscard]] inline Result<Config::ModelSpec> detector_spec(const Shape& shape,
                                                                     std::string_view task)
        {
            Config::ModelSpec spec;
            spec.input_shape = shape;
            SA_TRY_ASSIGN(spec.task, Config::parse_json(task, "<test>"));
            return std::move(spec);
        }

        /**
         * @brief Runs the output stage of @p decoder over the ports of @p model and selects.
         * @param values One image after the other, each as the ports of @p model lie.
         * @param rows Receives what decode_raw() writes, one list per image.
         */
        [[nodiscard]] inline Status decode_ports(
            ExecutionBackend& backend, Vision::Inference::DetectionDecoder& decoder,
            const Config::ModelSpec& spec, PortModel& model, const std::vector<double>& values,
            const Vision::Inference::DetectOptions& options, std::vector<std::vector<float>>& rows)
        {
            const std::int64_t batch = static_cast<std::int64_t>(values.size()) / model.values();
            const Shape extents{batch, model.values()};
            SA_TRY_ASSIGN(const std::unique_ptr<Train::OutputStage> stage,
                          decoder.make_output_stage(spec));
            Train::GraphOptions traced_with;
            traced_with.output_stage = stage.get();
            SA_TRY_ASSIGN(const Train::TracedStep traced,
                          Train::build_evaluation_graph(model, extents, traced_with));
            SA_TRY_ASSIGN(const NN::ModelState state,
                          NN::ModelState::create(backend.engine(), model));
            Graph::TensorPool pool(backend.engine());
            SA_TRY_ASSIGN(const std::unique_ptr<Train::EvaluationStep> step,
                          Train::EvaluationStep::make(backend, traced, state, pool));

            Vision::Inference::HostReadback readback(backend);
            const std::vector<NN::ModelOutputs::Entry>& outputs = traced.outputs.all();
            SA_TRY(decoder.bind(spec,
                                SushiRuntime::span<const NN::ModelOutputs::Entry>(
                                    outputs.data(), outputs.size()),
                                *step, batch, readback));

            SA_TRY_ASSIGN(SushiBLAS::Tensor input, allocate_tensor(backend.engine(), extents));
            write_tensor(input, values);
            SA_TRY(step->run(input));
            SA_TRY(readback.refresh());
            return decoder.decode_raw(options, rows);
        }

        /** @brief Expects the rows of one image, each value within a few roundoffs of it. */
        inline void expect_rows(const std::vector<float>& rows, const std::vector<double>& expected)
        {
            ASSERT_EQ(rows.size(), expected.size());
            for (std::size_t at = 0; at < rows.size(); ++at)
            {
                const double tolerance =
                    16.0 * TestSupport::unit_roundoff<float>() * (1.0 + expected[at]);
                EXPECT_NEAR(rows[at], expected[at], tolerance) << "value " << at;
            }
        }
    } // namespace Test
} // namespace SushiAI
