/**************************************************************************/
/* test_yolox_detection_loss.cpp                                          */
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
 * @file test_yolox_detection_loss.cpp
 * @brief Tests the YOLOX loss graph against the formula of its terms and a numeric gradient.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/autograd/backward.hpp>
#include <SushiAI/autograd/gradcheck.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/vision/training/yolox_detection_loss.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
using Graph::CompiledStep;
using Graph::GraphBuilder;
using Graph::TensorPool;
using Graph::ValueID;
using Vision::Training::YoloxLevelLossValues;
using Vision::Training::YoloxLossTermIDs;
using Vision::Training::YoloxLossValues;
// SaTest stays reachable inside a TEST_F body; see tests/vision/training/README.md.
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds the box gain of the cases. */
    constexpr float K_BOX_GAIN = 5.0f;

    /** @brief Holds the foreground count of the fixture, above 1 so the division shows. */
    constexpr double K_FOREGROUND = 2.0;

    /**
     * @brief Holds the absolute bound of the graph against the formula, both in double:
     *        16777216 times the double unit roundoff.
     */
    constexpr double K_VALUE_TOLERANCE = 16777216.0 * TestSupport::unit_roundoff<double>();

    /** @brief Holds the raw boxes of both cells; cell 1 is background. */
    const std::vector<double> K_BOXES = {0.3, 0.4, 0.1, -0.2, 0.5, -0.1, 0.2, 0.3};

    /** @brief Holds the objectness logits of both cells. */
    const std::vector<double> K_OBJECTNESS = {0.7, -1.1};

    /** @brief Holds the class logits of both cells, two classes each. */
    const std::vector<double> K_CLASSES = {0.2, -0.9, 0.6, 0.4};

    /** @brief Holds the target box of cell 0, x1 y1 x2 y2 in cells. */
    const std::vector<double> K_TARGET_BOX = {0.1, 0.2, 1.3, 1.5};

    /** @brief Holds the L1 target of cell 0. */
    const std::vector<double> K_L1_TARGET = {0.2, 0.35, 0.18, 0.26};

    /** @brief Returns the cross entropy of sigmoid(@p x) against @p y. */
    double logistic(double x, double y)
    {
        return std::max(x, 0.0) - x * y + std::log1p(std::exp(-std::fabs(x)));
    }

    /** @brief Returns the IoU of cell 0's predicted box against its target. */
    double cell_iou()
    {
        const double width = std::exp(K_BOXES[2]);
        const double height = std::exp(K_BOXES[3]);
        const double x1 = K_BOXES[0] - 0.5 * width;
        const double y1 = K_BOXES[1] - 0.5 * height;
        const double x2 = K_BOXES[0] + 0.5 * width;
        const double y2 = K_BOXES[1] + 0.5 * height;
        const double inter =
            std::max(0.0, std::min(x2, K_TARGET_BOX[2]) - std::max(x1, K_TARGET_BOX[0]))
            * std::max(0.0, std::min(y2, K_TARGET_BOX[3]) - std::max(y1, K_TARGET_BOX[1]));
        const double target = (K_TARGET_BOX[2] - K_TARGET_BOX[0])
                              * (K_TARGET_BOX[3] - K_TARGET_BOX[1]);

        return inter / (width * height + target - inter);
    }

    /** @brief Holds each term of the loss on the fixture, from its formula. */
    struct Expected
    {
        double box = 0.0;        /**< (1 - IoU^2) / n. */
        double objectness = 0.0; /**< Both cells / n. */
        double classes = 0.0;    /**< Cell 0 against 0.6 and 0 / n. */
        double l1 = 0.0;         /**< Cell 0's four distances / n. */
    };

    /** @brief Returns the terms of the fixture with the L1 switch at @p l1_switch. */
    Expected expected_terms(double l1_switch)
    {
        Expected terms;
        const double iou = cell_iou();
        terms.box = (1.0 - iou * iou) / K_FOREGROUND;
        terms.objectness =
            (logistic(K_OBJECTNESS[0], 1.0) + logistic(K_OBJECTNESS[1], 0.0)) / K_FOREGROUND;
        terms.classes =
            (logistic(K_CLASSES[0], 0.6) + logistic(K_CLASSES[1], 0.0)) / K_FOREGROUND;
        for (std::size_t at = 0; at < 4; ++at)
            terms.l1 += std::fabs(K_BOXES[at] - K_L1_TARGET[at]);
        terms.l1 *= l1_switch / K_FOREGROUND;

        return terms;
    }

    /** @brief Holds the loss over FLOAT64 ports of one 1 by 2 level, compiled with gradient. */
    class YoloxProbe
    {
        public:
            /** @brief Builds, differentiates and compiles the loss on @p backend. */
            explicit YoloxProbe(SushiAI::ExecutionBackend& backend) : pool_(backend.engine())
            {
                const GraphBuilder builder(graph_);
                level_.boxes = builder.parameter(shape(4), "boxes", DType::Float64);
                level_.objectness = builder.parameter(shape(1), "objectness", DType::Float64);
                level_.classes = builder.parameter(shape(2), "classes", DType::Float64);
                level_.grid = leaf(builder, 2, "grid");
                level_.box_mask = leaf(builder, 4, "box_mask");
                level_.box_targets = leaf(builder, 4, "box_targets");
                level_.box_weights = leaf(builder, 1, "box_weights");
                level_.objectness_targets = leaf(builder, 1, "objectness_targets");
                level_.objectness_weights = leaf(builder, 1, "objectness_weights");
                level_.class_targets = leaf(builder, 2, "class_targets");
                level_.class_weights = leaf(builder, 2, "class_weights");
                level_.l1_targets = leaf(builder, 4, "l1_targets");
                level_.l1_weights = leaf(builder, 4, "l1_weights");

                YoloxLossValues values;
                values.levels.push_back(level_);
                count_ = builder.input(Shape{1}, "foreground", DType::Float64);
                switch_ = builder.input(Shape{1}, "l1_switch", DType::Float64);
                values.foreground_count = count_;
                values.l1_switch = switch_;

                terms_ = Vision::Training::emit_yolox_detection_loss(builder, graph_, values,
                                                                     K_BOX_GAIN)
                             .value();

                const std::vector<ValueID> wrt = {level_.boxes, level_.objectness,
                                                  level_.classes};
                // The graph is fixed here, so a refusal is a defect: value() stops the test.
                gradients_ = Autograd::differentiate(
                                 graph_, terms_.total,
                                 SushiRuntime::span<const ValueID>(wrt.data(), wrt.size()))
                                 .value();

                SA_EXPECT_OK(pool_.materialise_leaves(graph_));
                Result<std::unique_ptr<CompiledStep>> compiled =
                    CompiledStep::compile(backend, graph_, pool_);
                SA_EXPECT_OK(compiled);
                if (compiled.has_value())
                    step_ = std::move(compiled).value();

                write_leaves();
            }

            /** @brief Returns whether the step compiled. */
            bool ready() const { return step_ != nullptr; }

            /** @brief Sets the L1 switch the next run reads. */
            void set_switch(double value)
            {
                const std::vector<double> held = {value};
                SaTest::write_tensor(pool_.tensor(switch_), held);
            }

            /** @brief Returns the graph's loss at @p point, or zero when it did not compile. */
            double value(SushiRuntime::span<const double> point)
            {
                if (step_ == nullptr)
                    return 0.0;

                run_at(point);
                return read(terms_.total);
            }

            /** @brief Returns element 0 of the value @p id after the last run. */
            double read(ValueID id)
            {
                return SaTest::read_tensor(pool_.tensor(id))[0];
            }

            /** @brief Returns the ids of the terms. */
            const YoloxLossTermIDs& terms() const { return terms_; }

            /** @brief Writes the analytic gradient at @p point into @p out. */
            void gradient(SushiRuntime::span<const double> point, SushiRuntime::span<double> out)
            {
                if (step_ == nullptr)
                    return;

                run_at(point);
                std::size_t at = 0;
                for (const ValueID id : gradients_)
                {
                    ASSERT_NE(id, Graph::K_NO_VALUE);
                    for (const double value : SaTest::read_tensor(pool_.tensor(id)))
                        out[at++] = value;
                }
                ASSERT_EQ(at, out.size());
            }

            /** @brief Returns the ports of the fixture as one point. */
            static std::vector<double> point()
            {
                std::vector<double> values = K_BOXES;
                values.insert(values.end(), K_OBJECTNESS.begin(), K_OBJECTNESS.end());
                values.insert(values.end(), K_CLASSES.begin(), K_CLASSES.end());
                return values;
            }

        private:
            /** @brief Returns the `[1, 1, 2, channels]` shape of a value. */
            static Shape shape(std::int64_t channels)
            {
                return Shape{1, 1, 2, channels};
            }

            /** @brief Declares one float64 leaf of the level. */
            static ValueID leaf(const GraphBuilder& builder, std::int64_t channels,
                                const char* name)
            {
                return builder.input(shape(channels), name, DType::Float64);
            }

            /** @brief Writes the leaves: cell 0 matched, cell 1 background. */
            void write_leaves()
            {
                if (step_ == nullptr)
                    return;

                const auto write = [this](ValueID id, const std::vector<double>& values)
                {
                    SaTest::write_tensor(pool_.tensor(id), values);
                };
                std::vector<double> targets = K_TARGET_BOX;
                targets.insert(targets.end(), {0.0, 0.0, 1.0, 1.0});
                std::vector<double> l1_targets = K_L1_TARGET;
                l1_targets.insert(l1_targets.end(), {0.0, 0.0, 0.0, 0.0});

                write(level_.grid, {0.0, 0.0, 1.0, 0.0});
                write(level_.box_mask, {1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0});
                write(level_.box_targets, targets);
                write(level_.box_weights, {1.0, 0.0});
                write(level_.objectness_targets, {1.0, 0.0});
                write(level_.objectness_weights, {1.0, 1.0});
                write(level_.class_targets, {0.6, 0.0, 0.0, 0.0});
                write(level_.class_weights, {1.0, 1.0, 0.0, 0.0});
                write(level_.l1_targets, l1_targets);
                write(level_.l1_weights, {1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0});
                write(count_, {K_FOREGROUND});
                set_switch(1.0);
            }

            /** @brief Writes @p point into the parameters and runs the step. */
            void run_at(SushiRuntime::span<const double> point)
            {
                SaTest::write_tensor(pool_.tensor(level_.boxes), point.subspan(0, 8));
                SaTest::write_tensor(pool_.tensor(level_.objectness), point.subspan(8, 2));
                SaTest::write_tensor(pool_.tensor(level_.classes), point.subspan(10, 4));
                SA_EXPECT_OK(step_->run());
            }

            Graph::Graph graph_;                 /**< @brief Holds the loss graph. */
            TensorPool pool_;                    /**< @brief Holds its tensors. */
            std::unique_ptr<CompiledStep> step_; /**< @brief Holds the step; null when refused. */
            YoloxLevelLossValues level_;         /**< @brief Holds the level's ids. */
            ValueID count_ = Graph::K_NO_VALUE;  /**< @brief Holds the foreground count. */
            ValueID switch_ = Graph::K_NO_VALUE; /**< @brief Holds the L1 switch. */
            YoloxLossTermIDs terms_;             /**< @brief Holds the root and the terms. */
            std::vector<ValueID> gradients_;     /**< @brief Holds the three port gradients. */
    };

    /** @brief Declares one level of 1 by 2 cells and two classes, without the L1 values. */
    YoloxLossValues declare_level_without_l1(const GraphBuilder& builder)
    {
        const auto declare = [&builder](std::int64_t channels, const char* name)
        {
            return builder.input(Shape{1, 1, 2, channels}, name, DType::Float32);
        };

        YoloxLevelLossValues level;
        level.boxes = declare(4, "boxes");
        level.objectness = declare(1, "objectness");
        level.classes = declare(2, "classes");
        level.grid = declare(2, "grid");
        level.box_mask = declare(4, "box_mask");
        level.box_targets = declare(4, "box_targets");
        level.box_weights = declare(1, "box_weights");
        level.objectness_targets = declare(1, "objectness_targets");
        level.objectness_weights = declare(1, "objectness_weights");
        level.class_targets = declare(2, "class_targets");
        level.class_weights = declare(2, "class_weights");

        YoloxLossValues values;
        values.levels.push_back(level);
        values.foreground_count = builder.input(Shape{1}, "foreground", DType::Float32);
        return values;
    }

    /** @brief Runs the loss on the test engine. */
    class Medium_YoloxDetectionLoss : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that each term and the total equal their formula, with the box gain. */
TEST_F(Medium_YoloxDetectionLoss, EachTermEqualsItsFormula)
{
    YoloxProbe probe(backend());
    ASSERT_TRUE(probe.ready());
    const std::vector<double> point = YoloxProbe::point();

    const double total = probe.value({point.data(), point.size()});

    const Expected expected = expected_terms(1.0);
    EXPECT_NEAR(probe.read(probe.terms().box), expected.box, K_VALUE_TOLERANCE);
    EXPECT_NEAR(probe.read(probe.terms().objectness), expected.objectness, K_VALUE_TOLERANCE);
    EXPECT_NEAR(probe.read(probe.terms().classes), expected.classes, K_VALUE_TOLERANCE);
    EXPECT_NEAR(probe.read(probe.terms().l1), expected.l1, K_VALUE_TOLERANCE);
    EXPECT_NEAR(total,
                static_cast<double>(K_BOX_GAIN) * expected.box + expected.objectness
                    + expected.classes + expected.l1,
                K_VALUE_TOLERANCE);
}

/** @brief Tests that the L1 switch at 0 zeroes the L1 term and drops it from the total. */
TEST_F(Medium_YoloxDetectionLoss, ASwitchedOffL1TermIsZero)
{
    YoloxProbe probe(backend());
    ASSERT_TRUE(probe.ready());
    probe.set_switch(0.0);
    const std::vector<double> point = YoloxProbe::point();

    const double total = probe.value({point.data(), point.size()});

    const Expected expected = expected_terms(0.0);
    EXPECT_EQ(probe.read(probe.terms().l1), 0.0);
    EXPECT_NEAR(total,
                static_cast<double>(K_BOX_GAIN) * expected.box + expected.objectness
                    + expected.classes,
                K_VALUE_TOLERANCE);
}

/** @brief Tests that the gradient of every port equals its numeric one. */
TEST_F(Medium_YoloxDetectionLoss, ThePortGradientsMatchNumericOnes)
{
    YoloxProbe probe(backend());
    ASSERT_TRUE(probe.ready());

    std::vector<double> probe_point = YoloxProbe::point();

    const Autograd::GradCheckResult result = Autograd::check_full_jacobian(
        [&probe](SushiRuntime::span<const double> at) { return probe.value(at); },
        [&probe](SushiRuntime::span<const double> at, SushiRuntime::span<double> out)
        { probe.gradient(at, out); },
        probe_point);

    EXPECT_TRUE(result.passed);
}

/** @brief Tests that a loss without an L1 switch emits no L1 term and reads no L1 leaf. */
TEST(Small_YoloxDetectionLoss, WithoutASwitchThereIsNoL1Term)
{
    Graph::Graph graph;
    const YoloxLossValues values = declare_level_without_l1(GraphBuilder(graph));

    const Result<YoloxLossTermIDs> terms = Vision::Training::emit_yolox_detection_loss(
        GraphBuilder(graph), graph, values, K_BOX_GAIN);

    SA_EXPECT_OK(terms);
    EXPECT_EQ(terms.value().l1, Graph::K_NO_VALUE);
    EXPECT_NE(terms.value().total, Graph::K_NO_VALUE);
}

/** @brief Tests that a missing leaf and a leaf of another shape stop the process. */
TEST(Medium_YoloxDetectionLossFatal, ALeafThatIsMissingOrMisshapenStopsTheProcess)
{
    Graph::Graph graph;
    const GraphBuilder builder(graph);
    YoloxLossValues missing = declare_level_without_l1(builder);
    YoloxLossValues misshapen = missing;
    missing.levels[0].grid = Graph::K_NO_VALUE;
    misshapen.levels[0].grid = misshapen.levels[0].box_weights;

    SA_EXPECT_FATAL(static_cast<void>(Vision::Training::emit_yolox_detection_loss(
                        builder, graph, missing, K_BOX_GAIN)),
                    "is missing the grid");
    SA_EXPECT_FATAL(static_cast<void>(Vision::Training::emit_yolox_detection_loss(
                        builder, graph, misshapen, K_BOX_GAIN)),
                    "reads the grid");
}
