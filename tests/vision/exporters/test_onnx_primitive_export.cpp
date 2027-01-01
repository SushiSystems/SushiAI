/**************************************************************************/
/* test_onnx_primitive_export.cpp                                         */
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
 * @file test_onnx_primitive_export.cpp
 * @brief Tests the ONNX form for runtimes of few operators.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <cstring>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/interchange/onnx_graph.hpp>
#include <SushiAI/io/imported_model.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/vision/exporters/onnx_export.hpp>
#include <SushiAI/vision/importers/onnx_import.hpp>

using namespace SushiAI;

namespace
{
    /** @brief Holds a 1x1 convolution of one channel, its normalisation and a mish. */
    constexpr std::string_view K_NORMALISED_MODEL = R"({
        "format_version": 2, "input": {"shape": [2, 2, 1]},
        "layers": [{"type": "conv2d", "filters": 1, "kernel": 1, "stride": 1, "padding": 0,
                    "use_bias": true},
                   {"type": "batchnorm2d", "bn_epsilon": 0.0625},
                   {"type": "mish"}],
        "outputs": [{"node": 2, "port": "output", "name": "y"}]})";

    /** @brief Names a record of a test model, its extents and its values. */
    struct Record
    {
        std::string name;          /**< The record name, `<row>.<field>`. */
        Shape shape;               /**< The extents. */
        std::vector<float> values; /**< The elements. */
    };

    /** @brief Returns the records of K_NORMALISED_MODEL. */
    std::vector<Record> normalised_records()
    {
        return {{"0.weight", Shape{1, 1, 1, 1}, {2.0f}}, {"0.bias", Shape{1}, {1.0f}},
                {"1.weight", Shape{1}, {3.0f}},          {"1.bias", Shape{1}, {0.25f}},
                {"1.running_mean", Shape{1}, {0.5f}},    {"1.running_var", Shape{1}, {0.1875f}}};
    }

    /** @brief Returns the model the JSON text @p text states, holding @p records. */
    Result<IO::ImportedModel> make_model(std::string_view text, const std::vector<Record>& records)
    {
        SA_TRY_ASSIGN(const Config::Value document, Config::parse_json(text, "test model"));
        IO::ImportedModel model;
        SA_TRY_ASSIGN(model.model, Config::parse_model(document, "test model"));
        for (const Record& record : records)
        {
            IO::ImportedTensor tensor;
            tensor.record.name = record.name;
            tensor.record.dtype = DType::Float32;
            tensor.record.shape = record.shape;
            tensor.payload.resize(record.values.size() * sizeof(float));
            std::memcpy(tensor.payload.data(), record.values.data(), tensor.payload.size());
            model.weights.push_back(std::move(tensor));
        }
        return model;
    }

    /** @brief Returns the graph of a 1x1 convolution and the activation row @p activation. */
    Result<Interchange::OnnxGraph> export_activation(const std::string& activation)
    {
        const std::string text = R"({"format_version": 2, "input": {"shape": [2, 2, 1]},
            "layers": [{"type": "conv2d", "filters": 1, "kernel": 1, "stride": 1, "padding": 0,
                        "use_bias": false}, )" +
                                 activation +
                                 R"(], "outputs": [{"node": 1, "port": "output", "name": "y"}]})";
        SA_TRY_ASSIGN(const IO::ImportedModel model,
                      make_model(text, {{"0.weight", Shape{1, 1, 1, 1}, {1.0f}}}));
        return Vision::Exporters::export_onnx_primitive_graph(model);
    }

    /** @brief Returns the operators of @p graph, each once. */
    std::set<std::string> operators_of(const Interchange::OnnxGraph& graph)
    {
        std::set<std::string> operators;
        for (const Interchange::OnnxNode& node : graph.nodes)
            operators.insert(node.op_type);
        return operators;
    }

    /** @brief Returns the float32 elements of the initializer @p name of @p graph. */
    std::vector<float> initializer_values(const Interchange::OnnxGraph& graph,
                                          const std::string& name)
    {
        std::vector<float> values;
        for (const Interchange::OnnxTensor& tensor : graph.initializers)
        {
            if (tensor.name != name)
                continue;
            values.resize(tensor.data.size() / sizeof(float));
            std::memcpy(values.data(), tensor.data.bytes().data(), tensor.data.size());
        }
        return values;
    }

    /** @brief Returns what @p node computes from @p first and @p second, as ONNX defines it. */
    float evaluate_node(const Interchange::OnnxNode& node, float first, float second)
    {
        if (node.op_type == "Sigmoid")
            return 1.0f / (1.0f + std::exp(-first));
        if (node.op_type == "Relu")
            return first > 0.0f ? first : 0.0f;
        if (node.op_type == "Sub")
            return first - second;
        if (node.op_type == "Mul")
            return first * second;
        return node.op_type == "Div" ? first / second : std::nanf("");
    }

    /** @brief Returns the output "y" of the nodes behind the Conv of @p graph, which gives @p x. */
    float evaluate_activation(const Interchange::OnnxGraph& graph, float x)
    {
        std::unordered_map<std::string, float> values;
        for (const Interchange::OnnxTensor& tensor : graph.initializers)
            values[tensor.name] = initializer_values(graph, tensor.name).front();
        for (const Interchange::OnnxNode& node : graph.nodes)
        {
            values[node.outputs[0]] =
                node.op_type == "Conv"
                    ? x
                    : evaluate_node(node, values.at(node.inputs[0]),
                                    node.inputs.size() > 1 ? values.at(node.inputs[1]) : 0.0f);
        }
        return values.at("y");
    }
} // namespace

/** @brief Tests that a normalised convolution with a mish is written in five operators. */
TEST(Small_OnnxPrimitiveExport, ANormalisedMishIsWrittenInFiveOperators)
{
    SA_ASSERT_OK_AND_ASSIGN(const IO::ImportedModel model,
                            make_model(K_NORMALISED_MODEL, normalised_records()));
    SA_ASSERT_OK_AND_ASSIGN(const Interchange::OnnxGraph graph,
                            Vision::Exporters::export_onnx_primitive_graph(model));

    EXPECT_EQ(operators_of(graph),
              (std::set<std::string>{"Conv", "Div", "Mul", "Sigmoid", "Sub"}));
}

/** @brief Tests the folded filter and bias: the factor is 3 / sqrt(0.1875 + 0.0625) = 6. */
TEST(Small_OnnxPrimitiveExport, ANormalisationScalesTheFilterAndTheBias)
{
    SA_ASSERT_OK_AND_ASSIGN(const IO::ImportedModel model,
                            make_model(K_NORMALISED_MODEL, normalised_records()));
    SA_ASSERT_OK_AND_ASSIGN(const Interchange::OnnxGraph graph,
                            Vision::Exporters::export_onnx_primitive_graph(model));

    ASSERT_EQ(graph.nodes.front().inputs.size(), 3u);
    EXPECT_EQ(initializer_values(graph, graph.nodes.front().inputs[1]),
              std::vector<float>{12.0f});
    EXPECT_EQ(initializer_values(graph, graph.nodes.front().inputs[2]),
              std::vector<float>{3.25f});
}

/** @brief Tests that the nodes of a mish give x tanh(log(1 + e^x)), far from zero too. */
TEST(Small_OnnxPrimitiveExport, TheNodesOfAMishGiveItsValue)
{
    SA_ASSERT_OK_AND_ASSIGN(const Interchange::OnnxGraph graph,
                            export_activation(R"({"type": "mish"})"));

    for (const float x : {-80.0f, -6.0f, -1.0f, -0.25f, 0.0f, 0.5f, 3.0f, 90.0f})
    {
        const double wide = x;
        const double expected = wide * std::tanh(std::log1p(std::exp(wide)));
        EXPECT_NEAR(evaluate_activation(graph, x), expected, 1e-6 * (1.0 + std::fabs(wide))) << x;
    }
}

/** @brief Tests that the nodes of a leaky_relu keep x above zero and scale it below. */
TEST(Small_OnnxPrimitiveExport, TheNodesOfALeakyReluGiveItsValue)
{
    SA_ASSERT_OK_AND_ASSIGN(const Interchange::OnnxGraph graph,
                            export_activation(R"({"type": "leaky_relu", "slope": 0.125})"));

    EXPECT_EQ(operators_of(graph), (std::set<std::string>{"Conv", "Mul", "Relu", "Sub"}));
    EXPECT_EQ(evaluate_activation(graph, 3.0f), 3.0f);
    EXPECT_EQ(evaluate_activation(graph, -8.0f), -1.0f);
}

/** @brief Tests that the importer reads each primitive activation back as its one row. */
TEST(Small_OnnxPrimitiveExport, EachActivationComesBackAsOneRow)
{
    for (const std::string type : {"mish", "leaky_relu", "silu", "relu", "sigmoid"})
    {
        SCOPED_TRACE(type);
        SA_ASSERT_OK_AND_ASSIGN(const Interchange::OnnxGraph graph,
                                export_activation(R"({"type": ")" + type + R"("})"));
        SA_ASSERT_OK_AND_ASSIGN(const IO::ImportedModel back,
                                Vision::Importers::import_onnx_model(graph, "model.onnx"));
        ASSERT_EQ(back.model.layers.size(), 2u);
        EXPECT_EQ(back.model.layers[1].type, type);
    }
}

/** @brief Tests that a convolution the model publishes keeps its normalisation beside it. */
TEST(Small_OnnxPrimitiveExport, APublishedConvolutionKeepsItsNormalisation)
{
    SA_ASSERT_OK_AND_ASSIGN(IO::ImportedModel model,
                            make_model(K_NORMALISED_MODEL, normalised_records()));
    model.model.outputs.push_back(Config::OutputSpec{0, "output", "raw"});
    SA_ASSERT_OK_AND_ASSIGN(const Interchange::OnnxGraph graph,
                            Vision::Exporters::export_onnx_primitive_graph(model));

    EXPECT_EQ(operators_of(graph).count("BatchNormalization"), 1u);
}
