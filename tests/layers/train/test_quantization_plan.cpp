/**************************************************************************/
/* test_quantization_plan.cpp                                             */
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
 * @file test_quantization_plan.cpp
 * @brief Tests the "quantization" block and the layers it quantises.
 * @author Mustafa Garip
 */

#include <memory>
#include <string_view>

#include <gtest/gtest.h>

#include <SushiAI/data/dataset.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/model_text/model_text.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/lora_adapter.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/nn/adapter_slot.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/train/adapter_rules.hpp>
#include <SushiAI/train/quantization_calibrator.hpp>
#include <SushiAI/train/quantization_plan.hpp>
#include <SushiAI/train/steps.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Returns the plan of the block @p text. */
    Result<Train::QuantizationPlan> plan_of(std::string_view text)
    {
        return Train::read_quantization_plan(SaTest::attributes_from(text), "quantization");
    }

    /** @brief Returns a model of two linear rows. */
    std::unique_ptr<NN::ModelGraph> two_rows()
    {
        NN::NodeRegistry registry;
        SA_EXPECT_OK(NN::register_layers(registry));
        return std::make_unique<NN::ModelGraph>(SaTest::require_value(NN::build_model(
            registry, SaTest::model_from(R"({"format_version": 2, "input": {"shape": [4]},
                "layers": [{"type": "linear", "units": 3}, {"type": "linear", "units": 2}]})"))));
    }
} // namespace

/** @brief Tests that every key is optional and states 8-bit per-channel grids. */
TEST(Small_QuantizationPlan, AnEmptyBlockStatesEightBitsForEveryLayer)
{
    SA_ASSERT_OK_AND_ASSIGN(const Train::QuantizationPlan plan, plan_of("{}"));

    EXPECT_EQ(plan.options.weight_bits, 8);
    EXPECT_EQ(plan.options.activation_bits, 8);
    EXPECT_TRUE(plan.options.per_channel);
    EXPECT_EQ(plan.targets, std::vector<std::string>{"*"});
    EXPECT_EQ(plan.calibration.method, Train::RangeMethod::MinMax);
}

/** @brief Tests that the stated numbers are read. */
TEST(Small_QuantizationPlan, ReadsTheStatedNumbers)
{
    SA_ASSERT_OK_AND_ASSIGN(const Train::QuantizationPlan plan, plan_of(R"({
        "weight_bits": 4, "activation_bits": 0, "per_channel": false, "learn_scale": true,
        "symmetric_activations": false, "targets": ["0"],
        "calibration": {"method": "percentile", "percentile": 99.9, "batches": 3}})"));

    EXPECT_EQ(plan.options.weight_bits, 4);
    EXPECT_EQ(plan.options.activation_bits, 0);
    EXPECT_FALSE(plan.options.per_channel);
    EXPECT_TRUE(plan.options.learn_scale);
    EXPECT_FALSE(plan.options.symmetric_activations);
    EXPECT_EQ(plan.calibration.method, Train::RangeMethod::Percentile);
    EXPECT_DOUBLE_EQ(plan.calibration.percentile, 99.9);
    EXPECT_EQ(plan.calibration.batches, 3);
}

/** @brief Tests that a key, a width or a method the block does not know is refused. */
TEST(Small_QuantizationPlan, RefusesWhatItCannotUse)
{
    SA_EXPECT_FAILURE(plan_of(R"({"bits": 8})"), StatusCode::InvalidDescription, "bits");
    SA_EXPECT_FAILURE(plan_of(R"({"weight_bits": 16})"), StatusCode::InvalidDescription,
                      "weight bits");
    SA_EXPECT_FAILURE(plan_of(R"({"calibration": {"method": "entropy"}})"),
                      StatusCode::InvalidDescription, "percentile");
}

/** @brief Tests that a target naming no layer and a layer holding a LoRA pair are refused. */
TEST(Small_QuantizationPlan, RefusesATargetItCannotQuantise)
{
    SA_ASSERT_OK_AND_ASSIGN(const Train::QuantizationPlan missing,
                            plan_of(R"({"targets": ["9"]})"));
    SA_ASSERT_OK_AND_ASSIGN(const Train::QuantizationPlan every, plan_of("{}"));
    const std::unique_ptr<NN::ModelGraph> model = two_rows();
    SA_ASSERT_OK_AND_ASSIGN(const Train::AdapterPlan lora, Train::read_adapter_plan(
        SaTest::attributes_from(R"({"type": "lora", "targets": ["0"]})"), "adapters"));

    SA_EXPECT_FAILURE(Train::attach_quantization(*two_rows(), missing),
                      StatusCode::InvalidDescription, "names no layer");
    SA_EXPECT_OK(Train::attach_adapters(*model, lora));
    SA_EXPECT_FAILURE(Train::attach_quantization(*model, every),
                      StatusCode::InvalidDescription, "already holds");
}

class Medium_QuantizationFitted : public SaTest::EngineTest
{

};

/** @brief Tests that a quantised model is refused until a calibration has fitted its scales. */
TEST_F(Medium_QuantizationFitted, RefusesAModelUntilItsScalesAreFitted)
{
    const std::unique_ptr<NN::ModelGraph> model = two_rows();
    SA_ASSERT_OK_AND_ASSIGN(const Train::QuantizationPlan every, plan_of("{}"));
    SA_EXPECT_OK(Train::attach_quantization(*model, every));
    SA_EXPECT_OK(Train::declare_parameters(*model, Shape{4}, DType::Float32));
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state,
                            NN::ModelState::create(backend().engine(), *model));
    SA_EXPECT_OK(NN::initialize(backend(), state));
    SaTest::write_tensor(*SaTest::require_value(state.tensor("0.weight")),
                         std::vector<double>(12, 0.5));
    SaTest::write_tensor(*SaTest::require_value(state.tensor("1.weight")),
                         std::vector<double>(6, 0.5));
    SA_EXPECT_FAILURE(Train::check_quantization_fitted(*model, state),
                      StatusCode::InvalidDescription, "'0' has no fitted");

    Data::SyntheticOptions options;
    options.batch_size = 2;
    options.batches = 1;
    options.features = 4;
    options.classes = 2;
    const std::unique_ptr<Data::SyntheticClassification> data = SaTest::require_value(
        Data::SyntheticClassification::make(backend(), options));
    Data::Batch batch;
    SA_EXPECT_OK(data->read(0, batch));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::QuantizationCalibrator> calibrator,
                            Train::QuantizationCalibrator::make(
                                backend(), *model, state, Shape{2, 4}, DType::Float32,
                                Train::CalibrationOptions{}));
    SA_EXPECT_OK(calibrator->observe(batch));
    SA_EXPECT_OK(calibrator->fit());

    SA_EXPECT_OK(Train::check_quantization_fitted(*model, state));
    EXPECT_EQ(calibrator->layer_count(), 2u);
}
