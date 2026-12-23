/**************************************************************************/
/* test_class_terms.cpp                                                   */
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
 * @file test_class_terms.cpp
 * @brief Tests the values the loss term factories refuse.
 * @author Mustafa Garip
 */

#include <limits>
#include <memory>
#include <gtest/gtest.h>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/class_terms.hpp>

using namespace SushiAI;

namespace
{
    constexpr double K_NAN = std::numeric_limits<double>::quiet_NaN();
} // namespace

/** @brief Tests that a focal loss refuses a negative gamma and an alpha out of [0, 1]. */
TEST(Small_ClassTerms, AFocalLossRefusesValuesOutOfRange)
{
    SA_EXPECT_FAILURE(Train::make_sigmoid_focal_terms(-1.0, 0.25).status(),
                      StatusCode::InvalidDescription, "gamma");
    SA_EXPECT_FAILURE(Train::make_sigmoid_focal_terms(2.0, 1.5).status(),
                      StatusCode::InvalidDescription, "alpha");
    SA_EXPECT_FAILURE(Train::make_softmax_focal_terms(K_NAN).status(),
                      StatusCode::InvalidDescription, "gamma");
}

/** @brief Tests that a varifocal loss refuses a negative alpha. */
TEST(Small_ClassTerms, AVarifocalLossRefusesANegativeAlpha)
{
    SA_EXPECT_FAILURE(Train::make_varifocal_terms(-0.1, 2.0).status(),
                      StatusCode::InvalidDescription, "varifocal");
}

/** @brief Tests that the noise-tolerant losses refuse their values out of range. */
TEST(Small_ClassTerms, TheNoiseTolerantLossesRefuseValuesOutOfRange)
{
    SA_EXPECT_FAILURE(Train::make_symmetric_cross_entropy_terms(0.1, 1.0, 0.0).status(),
                      StatusCode::InvalidDescription, "log_zero");
    SA_EXPECT_FAILURE(Train::make_generalized_cross_entropy_terms(0.0).status(),
                      StatusCode::InvalidDescription, "(0, 1]");
    SA_EXPECT_FAILURE(Train::make_generalized_cross_entropy_terms(1.5).status(),
                      StatusCode::InvalidDescription, "(0, 1]");
}

/** @brief Tests that sigmoid losses average their classes and softmax losses sum them. */
TEST(Small_ClassTerms, SigmoidTermsAverageAndSoftmaxTermsSum)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<const Train::ClassTerms> sigmoid,
                            Train::make_logistic_terms());
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<const Train::ClassTerms> softmax,
                            Train::make_cross_entropy_terms());

    EXPECT_TRUE(sigmoid->averages_classes());
    EXPECT_FALSE(softmax->averages_classes());
}
