/**************************************************************************/
/* test_margin_terms.cpp                                                  */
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
 * @file test_margin_terms.cpp
 * @brief Tests the values and gradients of the cosine margin losses.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/class_loss_objective.hpp>
#include <SushiAI/train/margin_terms.hpp>
#include <SushiAI/train/single_label_targets.hpp>
#include <tolerance.hpp>

#include "class_loss_probe.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief The samples and classes of every case. */
    constexpr std::int64_t K_ROWS = 2;
    constexpr std::int64_t K_CLASSES = 3;

    /** @brief Cosines away from the switch of ArcFace and from the ends of their range. */
    const std::vector<double> K_COSINES{0.7, -0.3, 0.2, -0.95, 0.6, -0.1};

    /** @brief The label of each row; row 1's label is past ArcFace's switch point. */
    const std::vector<double> K_LABELS{0.0, 0.0};

    /** @brief The margin and scale of the cases. */
    constexpr double K_MARGIN = 0.5;
    constexpr double K_SCALE = 4.0;

    /** @brief The rounded operations behind one loss, the sine and softmax included. */
    constexpr std::size_t K_OPERATIONS = 48;

    /** @brief Returns the mean cross entropy with each target cosine replaced by @p shift. */
    template <typename Shift>
    double expected_loss(Shift shift)
    {
        double total = 0.0;
        for (std::size_t row = 0; row < K_ROWS; ++row)
        {
            const std::size_t label = static_cast<std::size_t>(K_LABELS[row]);
            double sum = 0.0;
            double target = 0.0;
            for (std::size_t c = 0; c < K_CLASSES; ++c)
            {
                double cosine = K_COSINES[row * K_CLASSES + c];
                if (c == label)
                    cosine = shift(cosine);
                sum += std::exp(K_SCALE * cosine);
                if (c == label)
                    target = K_SCALE * cosine;
            }
            total -= target - std::log(sum);
        }

        return total / static_cast<double>(K_ROWS);
    }

    class Medium_MarginTerms : public SaTest::EngineTest
    {
        protected:
            /** @brief Expects the loss of @p terms over K_COSINES to be @p expected. */
            void expect_margin(Result<std::unique_ptr<const Train::ClassTerms>> terms,
                               double expected)
            {
                Train::ClassLossParts parts;
                parts.terms = SaTest::require_value(std::move(terms));
                parts.targets = SaTest::require_value(Train::make_single_label_targets());
                SA_ASSERT_OK_AND_ASSIGN(
                    const std::unique_ptr<Train::ClassLossObjective> objective,
                    Train::ClassLossObjective::make("probed", K_ROWS, K_CLASSES,
                                                    std::move(parts), {}, DType::Float64));
                Data::Batch batch;
                ASSERT_TRUE(SaTest::status_is_ok(SaTest::add_target(
                    backend(), batch, Data::K_ROLE_LABELS, Shape{K_ROWS}, DType::Int32,
                    K_LABELS)));
                SaTest::ClassLossProbe probe(backend(), *objective, Shape{K_ROWS, K_CLASSES},
                                             batch);

                EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_relative_error<double>(
                    probe.value(K_COSINES), expected, K_OPERATIONS)));
                probe.expect_gradient_matches(K_COSINES);
            }
    };
} // namespace

/** @brief Tests that CosFace takes its margin off the target's cosine. */
TEST_F(Medium_MarginTerms, CosFaceSubtractsTheMargin)
{
    expect_margin(Train::make_additive_margin_terms(K_SCALE, K_MARGIN),
                  expected_loss([](double c) { return c - K_MARGIN; }));
}

/** @brief Tests that ArcFace widens the angle and falls linearly past the switch point. */
TEST_F(Medium_MarginTerms, ArcFaceWidensTheTargetAngle)
{
    expect_margin(Train::make_angular_margin_terms(K_SCALE, K_MARGIN),
                  expected_loss([](double c)
                  {
                      if (c <= -std::cos(K_MARGIN))
                          return c - K_MARGIN * std::sin(K_MARGIN);
                      return std::cos(std::acos(c) + K_MARGIN);
                  }));
}

/** @brief Tests that a scale of 0 and an angle of 2 radians are refused. */
TEST(Small_MarginTerms, RefusesAScaleOfZeroAndAWideAngle)
{
    SA_EXPECT_FAILURE(Train::make_additive_margin_terms(0.0, 0.3).status(),
                      StatusCode::InvalidDescription, "CosFace");
    SA_EXPECT_FAILURE(Train::make_angular_margin_terms(30.0, 2.0).status(),
                      StatusCode::InvalidDescription, "ArcFace");
}
