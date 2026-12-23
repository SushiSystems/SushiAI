/**************************************************************************/
/* test_quantization_calibrator.cpp                                       */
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
 * @file test_quantization_calibrator.cpp
 * @brief Tests the fitted scales and the error a calibrated layer makes.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/data/dataset.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/model_text/model_text.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/train/quantization_calibrator.hpp>
#include <SushiAI/train/steps.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    constexpr std::size_t K_ROWS = 4;
    constexpr std::size_t K_IN = 6;
    constexpr std::size_t K_OUT = 3;

    class Medium_QuantizationCalibrator : public SaTest::EngineTest,
                                          public ::testing::WithParamInterface<int>
    {

    };
} // namespace

/**
 * @brief Tests that the fitted scales cover the weight and the input, and that each output of
 *        the calibrated layer is within the rounding bound of the float one.
 */
TEST_P(Medium_QuantizationCalibrator, TheCalibratedOutputIsWithinTheRoundingBound)
{
    const int bits = GetParam();
    const double q_max = (1 << (bits - 1)) - 1;
    NN::NodeRegistry registry;
    SA_EXPECT_OK(NN::register_layers(registry));
    NN::ModelGraph model = SaTest::require_value(NN::build_model(
        registry, SaTest::model_from(R"({"format_version": 2, "input": {"shape": [6]},
            "layers": [{"type": "linear", "units": 3}]})")));
    Train::QuantizationPlan plan;
    plan.options.weight_bits = bits;
    plan.options.activation_bits = bits;
    SA_EXPECT_OK(Train::attach_quantization(model, plan));
    SA_EXPECT_OK(Train::declare_parameters(model, Shape{K_IN}, DType::Float32));
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state,
                            NN::ModelState::create(backend().engine(), model));
    std::vector<double> weight(K_OUT * K_IN);
    for (std::size_t i = 0; i < weight.size(); ++i)
        weight[i] = std::sin(1.0 + static_cast<double>(i));
    SaTest::write_tensor(*SaTest::require_value(state.tensor("0.weight")), weight);
    SaTest::write_tensor(*SaTest::require_value(state.tensor("0.bias")),
                         std::vector<double>{0.1, -0.2, 0.3});

    Data::SyntheticOptions options;
    options.batch_size = K_ROWS;
    options.batches = 1;
    options.features = K_IN;
    options.classes = K_OUT;
    const std::unique_ptr<Data::SyntheticClassification> data = SaTest::require_value(
        Data::SyntheticClassification::make(backend(), options));
    Data::Batch batch;
    SA_EXPECT_OK(data->read(0, batch));

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::QuantizationCalibrator> calibrator,
                            Train::QuantizationCalibrator::make(
                                backend(), model, state, Shape{K_ROWS, K_IN}, DType::Float32,
                                Train::CalibrationOptions{}));
    SA_EXPECT_OK(calibrator->observe(batch));
    SA_EXPECT_OK(calibrator->fit());

    SA_ASSERT_OK_AND_ASSIGN(const Train::TracedStep traced,
                            Train::build_evaluation_graph(model, Shape{K_ROWS, K_IN}));
    Graph::TensorPool pool(backend().engine());
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::EvaluationStep> step,
                            Train::EvaluationStep::make(backend(), traced, state, pool));
    SA_EXPECT_OK(step->run_batch(batch));
    SA_ASSERT_OK_AND_ASSIGN(const SushiBLAS::Tensor* const output,
                            step->output(traced.outputs.all().front().first));

    const std::vector<double> x = SaTest::read_tensor(batch.inputs);
    const std::vector<double> y = SaTest::read_tensor(*output);
    double input_range = 0.0;
    for (const double v : x)
        input_range = std::max(input_range, std::abs(v));
    const double input_scale = input_range / q_max;
    for (std::size_t o = 0; o < K_OUT; ++o)
    {
        double largest = 0.0;
        for (std::size_t k = 0; k < K_IN; ++k)
            largest = std::max(largest, std::abs(weight[o * K_IN + k]));
        const double weight_scale = largest / q_max;
        for (std::size_t r = 0; r < K_ROWS; ++r)
        {
            double exact = o == 0 ? 0.1 : o == 1 ? -0.2 : 0.3;
            // Each rounding is off by at most half a step; FLOAT32 adds a little more.
            double bound = 1e-5;
            for (std::size_t k = 0; k < K_IN; ++k)
            {
                const double w = weight[o * K_IN + k];
                const double v = x[r * K_IN + k];
                exact += w * v;
                bound += std::abs(w) * input_scale / 2 + std::abs(v) * weight_scale / 2 +
                         input_scale * weight_scale / 4;
            }
            EXPECT_NEAR(y[r * K_OUT + o], exact, bound) << "row " << r << " output " << o;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Bits, Medium_QuantizationCalibrator, ::testing::Values(4, 8));
