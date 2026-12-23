/**************************************************************************/
/* test_distillation_objective.cpp                                        */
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
 * @file test_distillation_objective.cpp
 * @brief Tests the distillation losses: gradients, values, descent and refusals.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/distillation_objective.hpp>
#include <SushiAI/train/sum_objective.hpp>

#include "class_loss_probe.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;
using SaTest::require_value;

namespace
{
    /** @brief The teacher's logits of two rows of three classes. */
    const std::vector<double> K_TEACHER{2.0, 0.5, -1.0, -0.5, 1.5, 0.0};

    /** @brief The student's logits it starts from. */
    const std::vector<double> K_STUDENT{0.1, 0.4, -0.3, 0.8, -0.2, 0.6};

    /** @brief Returns the objective of @p section over the two rows. */
    std::unique_ptr<Train::Objective> distillation(std::string_view section)
    {
        Train::ObjectiveContext given;
        given.batch = 2;
        given.outputs = {Train::OutputShape{"logits", Shape{2, 3}}};
        return require_value(Train::make_distillation(
            given, require_value(Config::parse_json(section, "<test>")), "objective"));
    }

    /** @brief Returns a batch holding the teacher's logits. */
    Data::Batch teacher_batch(ExecutionBackend& backend)
    {
        Data::Batch batch;
        SA_EXPECT_OK(SaTest::add_target(backend, batch, "teacher_logits", Shape{2, 3},
                                        DType::Float32, K_TEACHER));
        return batch;
    }

    class Medium_DistillationObjective : public SaTest::EngineTest,
                                         public ::testing::WithParamInterface<std::string_view>
    {

    };
} // namespace

/** @brief Tests that the gradient of each divergence matches central differences. */
TEST_P(Medium_DistillationObjective, TheGradientMatchesCentralDifferences)
{
    const std::unique_ptr<Train::Objective> objective = distillation(
        std::string(R"({"loss": ")") + std::string(GetParam()) + R"("})");
    SaTest::ClassLossProbe probe(backend(), *objective, Shape{2, 3}, teacher_batch(backend()));

    probe.expect_gradient_matches(K_STUDENT);
}

/** @brief Tests that a sum takes a distillation term, which its batch alone feeds. */
TEST(Small_DistillationObjective, ASumTakesADistillationTerm)
{
    std::vector<Train::SumTerm> terms;
    terms.push_back(Train::SumTerm{distillation("{}"), 1.0});

    SA_EXPECT_OK(Train::SumObjective::make(std::move(terms)).status());
}

/** @brief Tests that the teacher's own logits cost nothing. */
TEST_P(Medium_DistillationObjective, TheTeachersOwnLogitsCostNothing)
{
    const std::unique_ptr<Train::Objective> objective = distillation(
        std::string(R"({"loss": ")") + std::string(GetParam()) + R"("})");
    SaTest::ClassLossProbe probe(backend(), *objective, Shape{2, 3}, teacher_batch(backend()));

    EXPECT_NEAR(probe.value(K_TEACHER), 0.0, 1e-7);
}

/** @brief Tests that descending the gradient lowers the divergence from the teacher. */
TEST_P(Medium_DistillationObjective, DescentLowersTheDivergence)
{
    const std::unique_ptr<Train::Objective> objective = distillation(
        std::string(R"({"loss": ")") + std::string(GetParam()) + R"("})");
    SaTest::ClassLossProbe probe(backend(), *objective, Shape{2, 3}, teacher_batch(backend()));
    std::vector<double> student = K_STUDENT;
    const double before = probe.value(student);

    std::vector<double> gradient(student.size());
    for (int step = 0; step < 60; ++step)
    {
        probe.grad(student, gradient);
        for (std::size_t i = 0; i < student.size(); ++i)
            student[i] -= 0.2 * gradient[i];
    }

    EXPECT_LT(probe.value(student), before * 0.5);
}

INSTANTIATE_TEST_SUITE_P(Divergences, Medium_DistillationObjective,
                         ::testing::Values("forward_kl", "reverse_kl", "gjs"),
                         [](const ::testing::TestParamInfo<std::string_view>& info)
                         { return std::string(info.param); });

/** @brief Tests the forward loss against T^2 KL(teacher || student) on the host. */
class Medium_DistillationValue : public SaTest::EngineTest {};

TEST_F(Medium_DistillationValue, TheForwardLossIsTheScaledKullbackLeibler)
{
    const double temperature = 3.0;
    const std::unique_ptr<Train::Objective> objective =
        distillation(R"({"temperature": 3})");
    SaTest::ClassLossProbe probe(backend(), *objective, Shape{2, 3}, teacher_batch(backend()));

    double expected = 0.0;
    for (std::size_t row = 0; row < 2; ++row)
    {
        double teacher_sum = 0.0;
        double student_sum = 0.0;
        for (std::size_t c = 0; c < 3; ++c)
        {
            teacher_sum += std::exp(K_TEACHER[row * 3 + c] / temperature);
            student_sum += std::exp(K_STUDENT[row * 3 + c] / temperature);
        }
        for (std::size_t c = 0; c < 3; ++c)
        {
            const double p = std::exp(K_TEACHER[row * 3 + c] / temperature) / teacher_sum;
            const double q = std::exp(K_STUDENT[row * 3 + c] / temperature) / student_sum;
            expected += p * std::log(p / q);
        }
    }

    EXPECT_NEAR(probe.value(K_STUDENT), expected * temperature * temperature / 2.0, 1e-6);
}

/** @brief Tests that settings no divergence reads are refused. */
TEST(Small_DistillationObjective, RefusesSettingsNoLossCanUse)
{
    Train::ObjectiveContext given;
    given.batch = 2;
    given.outputs = {Train::OutputShape{"logits", Shape{2, 3}}};
    const auto refuse = [&given](std::string_view section)
    {
        return Train::make_distillation(
                   given, require_value(Config::parse_json(section, "<test>")), "objective")
            .status();
    };

    SA_EXPECT_FAILURE(refuse(R"({"temperature": 0})"), StatusCode::InvalidDescription,
                      "temperature");
    SA_EXPECT_FAILURE(refuse(R"({"loss": "mse"})"), StatusCode::InvalidDescription, "gjs");
    SA_EXPECT_FAILURE(refuse(R"({"pi": 0.5})"), StatusCode::InvalidDescription, "pi");
    SA_EXPECT_FAILURE(refuse(R"({"loss": "gjs", "pi": 1.0})"), StatusCode::InvalidDescription,
                      "pi");
}
