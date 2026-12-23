/**************************************************************************/
/* test_evaluation_teacher.cpp                                            */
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
 * @file test_evaluation_teacher.cpp
 * @brief Tests that an evaluation teacher copies the step's outputs into its roles.
 * @author Mustafa Garip
 */

#include <memory>
#include <tuple>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/train/evaluation_teacher.hpp>
#include <SushiAI/train/steps.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Returns twice its input and holds no state. */
    struct Doubler
    {
        /** @brief Lists no state. */
        static constexpr auto fields()
        {
            return std::tuple<>{};
        }

        /** @brief Traces x + x. */
        Graph::ValueID forward(const NN::Trace& trace, Graph::ValueID x)
        {
            return trace.value_or_fail(trace.builder().add(x, x), x);
        }

        /** @brief Returns @p input. */
        Result<Shape> output_shape(const Shape& input) const
        {
            return input;
        }
    };

    /** @brief Builds the evaluation step of a Doubler over [2, 3] inputs. */
    class Medium_EvaluationTeacher : public SaTest::EngineTest
    {
        protected:
            /** @brief Traces, creates the state and compiles the step. */
            void SetUp() override
            {
                SA_ASSERT_OK_AND_ASSIGN(traced, Train::build_evaluation_graph(model, Shape{2, 3}));
                SA_ASSERT_OK_AND_ASSIGN(NN::ModelState made,
                                        NN::ModelState::create(backend().engine(), model));
                state = std::make_unique<NN::ModelState>(std::move(made));
                pool = std::make_unique<Graph::TensorPool>(backend().engine());
                SA_ASSERT_OK_AND_ASSIGN(
                    step, Train::EvaluationStep::make(backend(), traced, *state, *pool));
            }

            Doubler model;
            Train::TracedStep traced;
            std::unique_ptr<NN::ModelState> state;
            std::unique_ptr<Graph::TensorPool> pool;
            std::unique_ptr<Train::EvaluationStep> step;
    };
} // namespace

/** @brief Tests that the role holds the step's output of the inputs. */
TEST_F(Medium_EvaluationTeacher, TheRoleHoldsTheOutputOfTheInputs)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Train::EvaluationTeacher> teacher,
        Train::EvaluationTeacher::make(*step, traced.outputs, {{"teacher_logits", ""}}));
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor inputs,
                            allocate_tensor(backend().engine(), Shape{2, 3}, DType::Float32,
                                            TensorAccess::Host));
    SaTest::write_tensor(inputs, std::vector<double>{1, 2, 3, 4, 5, 6});
    std::vector<Data::BatchTarget> targets(1);
    targets[0].role = "teacher_logits";
    SA_ASSERT_OK_AND_ASSIGN(targets[0].values,
                            allocate_tensor(backend().engine(), Shape{2, 3}, DType::Float32,
                                            TensorAccess::Host));

    SA_EXPECT_OK(teacher->fill(inputs, targets));

    ASSERT_EQ(teacher->targets().size(), 1u);
    EXPECT_EQ(teacher->targets()[0].sample_shape, (Shape{3}));
    EXPECT_EQ(SaTest::read_tensor(targets[0].values),
              (std::vector<double>{2, 4, 6, 8, 10, 12}));
}

/** @brief Tests that an output the step does not publish is refused. */
TEST_F(Medium_EvaluationTeacher, AnUnpublishedOutputIsRefused)
{
    SA_EXPECT_FAILURE(Train::EvaluationTeacher::make(*step, traced.outputs,
                                                     {{"teacher_logits", "missing"}})
                          .status(),
                      StatusCode::InvalidDescription, "missing");
}
