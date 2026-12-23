/**************************************************************************/
/* test_calibration.cpp                                                   */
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
 * @file test_calibration.cpp
 * @brief Tests temperature fitting, the loss, the calibration error and the Brier score.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "calibration_test_support.hpp"
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/calibration.hpp>
#include <support/test_names.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
using namespace SushiAI::Train;
namespace SaTest = SushiAI::Test;
using Support::LogitSet;
using Support::overconfident_groups;
using Support::three_to_one_margin;

namespace
{
    /** @brief Holds the threshold of 1: the derived bound itself is what the error is held to. */
    constexpr double K_WHOLE_BOUND = 1.0;

    /** @brief Holds the groups of four rows the sets below have. */
    constexpr std::size_t K_GROUPS = 2;

    /** @brief Holds the rows of such a set. */
    constexpr std::size_t K_ROWS = K_GROUPS * Support::K_GROUP_ROWS;

    /** @brief Holds the rounded operations of one loss evaluation beyond one per row. */
    constexpr std::size_t K_EXTRA_OPERATIONS = 8;

    /** @brief Holds the share of the rows a calibrated group gets right: 3 of 4. */
    constexpr double K_RIGHT_SHARE = 0.75;

    /** @brief Returns the least loss of a calibrated group: three rows lose ln(4/3), one ln 4. */
    double least_loss()
    {
        return (3.0 * std::log(1.0 / K_RIGHT_SHARE) + std::log(1.0 / (1.0 - K_RIGHT_SHARE)))
               / 4.0;
    }

    /**
     * @brief Returns the bound on |ln T - ln factor| of a fit over the overconfident groups.
     * @see test_calibration.md, section "TheFittedTemperatureEqualsTheFactor".
     */
    double fit_bound()
    {
        const double margin = three_to_one_margin();
        const double second_derivative = margin * margin * K_RIGHT_SHARE * (1.0 - K_RIGHT_SHARE);
        const double evaluation_error =
            static_cast<double>(K_ROWS + K_EXTRA_OPERATIONS)
            * TestSupport::unit_roundoff<double>() * least_loss();

        return K_TEMPERATURE_LOG_TOLERANCE + TestSupport::unit_roundoff<float>()
               + std::sqrt(4.0 * evaluation_error / second_derivative);
    }

    /** @brief Holds a factor of overconfidence. */
    struct FactorCase
    {
        const char* label; /**< The name the row prints. */
        double factor;     /**< The factor the logits of a calibrated set are scaled by. */
    };

    /** @brief Provides the factors of overconfidence the fit must recover. */
    class Small_TrainTemperatureScalingFactor
        : public ::testing::TestWithParam<FactorCase>
    {

    };

    /** @brief Names a set the calibration functions refuse and what the refusal says. */
    struct SetCase
    {
        const char* label;                  /**< The name the row prints. */
        std::vector<float> logits;          /**< The logits. */
        std::vector<std::int32_t> labels;   /**< The labels. */
        std::int64_t classes;               /**< The classes. */
        const char* first;                  /**< A fragment the refusal names. */
        const char* second;                 /**< A second fragment, or an empty text. */
    };

    /** @brief Provides the sets fit_temperature refuses. */
    class Small_TrainTemperatureScalingSet : public ::testing::TestWithParam<SetCase>
    {

    };

    /** @brief Provides the temperatures the loss refuses. */
    class Small_TrainTemperatureScalingTemperature
        : public ::testing::TestWithParam<double>
    {

    };

    /** @brief Returns the name a row prints. */
    template <typename Case>
    std::string label_of(const ::testing::TestParamInfo<Case>& info)
    {
        return ::SushiAI::Test::parameter_name(info.param.label);
    }
} // namespace

/** @brief Tests that the fitted temperature is the factor the logits were made overconfident by. */
TEST_P(Small_TrainTemperatureScalingFactor, TheFittedTemperatureEqualsTheFactor)
{
    const double factor = GetParam().factor;
    const LogitSet set = overconfident_groups(factor, K_GROUPS);

    SA_ASSERT_OK_AND_ASSIGN(
        const double fitted,
        fit_temperature(set.logits_span(), set.labels_span(), Support::K_CLASSES));

    EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_error(
        std::log(fitted), std::log(factor), fit_bound(), K_WHOLE_BOUND)));
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_TrainTemperatureScalingFactor,
                         ::testing::Values(FactorCase{"One", 1.0}, FactorCase{"OneAndAHalf", 1.5},
                                           FactorCase{"Two", 2.0}, FactorCase{"Four", 4.0}),
                         label_of<FactorCase>);

/** @brief Tests that the loss of an overconfident set is the value worked out by hand. */
TEST(Small_TrainTemperatureScaling, TheLossOfAnOverconfidentSetIsTheHandValue)
{
    // At a factor of 2 the margin is 2 ln 3, so a row is right with probability 9/10.
    const LogitSet set = overconfident_groups(2.0, K_GROUPS);
    const double expected = (3.0 * std::log(10.0 / 9.0) + std::log(10.0)) / 4.0;

    // A row's loss moves by at most its margin's change; see the sidecar for the bound.
    const double bound =
        2.0 * three_to_one_margin() * TestSupport::unit_roundoff<float>()
        + static_cast<double>(K_ROWS + K_EXTRA_OPERATIONS) * TestSupport::unit_roundoff<double>()
              * expected;

    SA_ASSERT_OK_AND_ASSIGN(
        const double loss,
        mean_negative_log_likelihood(set.logits_span(), set.labels_span(), Support::K_CLASSES,
                                     1.0));

    EXPECT_TRUE(TestSupport::is_within(
        TestSupport::measure_error(loss, expected, bound, K_WHOLE_BOUND)));
}

/** @brief Tests that dividing the logits by a temperature is the same as scaling them down. */
TEST(Small_TrainTemperatureScaling, ATemperatureDividesTheLogits)
{
    // Doubling a float is exact, so factor 2 over temperature 2 is factor 1 bit for bit.
    const LogitSet doubled = overconfident_groups(2.0, K_GROUPS);
    const LogitSet plain = overconfident_groups(1.0, K_GROUPS);

    SA_ASSERT_OK_AND_ASSIGN(
        const double divided,
        mean_negative_log_likelihood(doubled.logits_span(), doubled.labels_span(),
                                     Support::K_CLASSES, 2.0));
    SA_ASSERT_OK_AND_ASSIGN(
        const double reference,
        mean_negative_log_likelihood(plain.logits_span(), plain.labels_span(),
                                     Support::K_CLASSES, 1.0));

    EXPECT_EQ(divided, reference);
}

/** @brief Tests that scaling by the fitted temperature lowers the loss of an overconfident set. */
TEST(Small_TrainTemperatureScaling, TheFittedTemperatureLowersTheLoss)
{
    const LogitSet set = overconfident_groups(2.0, K_GROUPS);

    SA_ASSERT_OK_AND_ASSIGN(
        const double fitted,
        fit_temperature(set.logits_span(), set.labels_span(), Support::K_CLASSES));
    SA_ASSERT_OK_AND_ASSIGN(
        const double before,
        mean_negative_log_likelihood(set.logits_span(), set.labels_span(), Support::K_CLASSES,
                                     1.0));
    SA_ASSERT_OK_AND_ASSIGN(
        const double after,
        mean_negative_log_likelihood(set.logits_span(), set.labels_span(), Support::K_CLASSES,
                                     fitted));

    EXPECT_LT(after, before);
}

/** @brief Tests that the same set gives the same temperature, bit for bit. */
TEST(Small_TrainTemperatureScaling, TheSameSetGivesTheSameTemperature)
{
    const LogitSet set = overconfident_groups(3.0, K_GROUPS);

    SA_ASSERT_OK_AND_ASSIGN(
        const double first,
        fit_temperature(set.logits_span(), set.labels_span(), Support::K_CLASSES));
    SA_ASSERT_OK_AND_ASSIGN(
        const double second,
        fit_temperature(set.logits_span(), set.labels_span(), Support::K_CLASSES));

    EXPECT_EQ(first, second);
}

/** @brief Tests that a set the logits all predict has no finite minimum and fits the lowest T. */
TEST(Small_TrainTemperatureScaling, ASetEveryRowOfWhichIsRightFitsTheLowestTemperature)
{
    const std::vector<float> logits = {5.0f, 0.0f, 5.0f, 0.0f};
    const std::vector<std::int32_t> labels = {0, 0};

    SA_ASSERT_OK_AND_ASSIGN(
        const double fitted,
        fit_temperature(SushiRuntime::span<const float>(logits.data(), logits.size()),
                        SushiRuntime::span<const std::int32_t>(labels.data(), labels.size()),
                        Support::K_CLASSES));

    // The search stops with the bracket K_TEMPERATURE_LOG_TOLERANCE wide at the lower end.
    EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_error(
        std::log(fitted), std::log(K_MIN_TEMPERATURE), K_TEMPERATURE_LOG_TOLERANCE,
        K_WHOLE_BOUND)));
}

/** @brief Tests that a set the logits all miss fits the highest temperature. */
TEST(Small_TrainTemperatureScaling, ASetEveryRowOfWhichIsWrongFitsTheHighestTemperature)
{
    const std::vector<float> logits = {5.0f, 0.0f, 5.0f, 0.0f};
    const std::vector<std::int32_t> labels = {1, 1};

    SA_ASSERT_OK_AND_ASSIGN(
        const double fitted,
        fit_temperature(SushiRuntime::span<const float>(logits.data(), logits.size()),
                        SushiRuntime::span<const std::int32_t>(labels.data(), labels.size()),
                        Support::K_CLASSES));

    // The search stops with the bracket K_TEMPERATURE_LOG_TOLERANCE wide at the upper end.
    EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_error(
        std::log(fitted), std::log(K_MAX_TEMPERATURE), K_TEMPERATURE_LOG_TOLERANCE,
        K_WHOLE_BOUND)));
}

/** @brief Tests that a set that is no rows of classes is refused naming what is wrong. */
TEST_P(Small_TrainTemperatureScalingSet, TheFitRefusesASetThatDoesNotFit)
{
    const SetCase& row = GetParam();

    SA_EXPECT_FAILURE(
        fit_temperature(SushiRuntime::span<const float>(row.logits.data(), row.logits.size()),
                        SushiRuntime::span<const std::int32_t>(row.labels.data(),
                                                               row.labels.size()),
                        row.classes),
        StatusCode::InvalidDescription, "fit_temperature", row.first, row.second);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_TrainTemperatureScalingSet,
    ::testing::Values(
        SetCase{"NoRow", {}, {}, 2, "holds no row", ""},
        SetCase{"OneClass", {1.0f, 2.0f}, {0, 0}, 1, "1 classes", "at least 2"},
        SetCase{"ALogitCountThatIsNoRows", {1.0f, 2.0f, 3.0f}, {0, 1}, 2, "3 logits",
                "2 rows of 2 classes"},
        SetCase{"ALabelPastTheClasses", {1.0f, 2.0f, 3.0f, 4.0f}, {0, 2}, 2, "row 1",
                "label 2"},
        SetCase{"ANegativeLabel", {1.0f, 2.0f}, {-1}, 2, "row 0", "label -1"},
        SetCase{"ANaNLogit", {1.0f, std::numeric_limits<float>::quiet_NaN()}, {0}, 2,
                "element 1", "not finite"},
        SetCase{"AnInfiniteLogit", {std::numeric_limits<float>::infinity(), 0.0f}, {0}, 2,
                "element 0", "not finite"}),
    label_of<SetCase>);

/** @brief Tests that the loss refuses a temperature that is not positive and finite. */
TEST_P(Small_TrainTemperatureScalingTemperature, TheLossRefusesATemperatureOutOfRange)
{
    const LogitSet set = overconfident_groups(1.0, 1);

    SA_EXPECT_FAILURE(mean_negative_log_likelihood(set.logits_span(), set.labels_span(),
                                                   Support::K_CLASSES, GetParam()),
                      StatusCode::InvalidDescription, "mean_negative_log_likelihood",
                      "finite and positive");
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_TrainTemperatureScalingTemperature,
    ::testing::Values(0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
                      std::numeric_limits<double>::infinity()));

namespace
{
    /** @brief Holds the largest slope of the logistic function, at its middle. */
    constexpr double K_LARGEST_SLOPE = 0.25;

    /** @brief Holds the rounded operations of the sums of one evaluation. */
    constexpr std::size_t K_OPERATIONS = 8;

    /** @brief Returns four rows: margins 2 ln 3, 2 ln 3, ln 3, ln 3 with the labels 0, 1, 0, 0. */
    LogitSet hand_set()
    {
        const float wide = static_cast<float>(2.0 * three_to_one_margin());
        const float narrow = static_cast<float>(three_to_one_margin());

        LogitSet set;
        set.logits = {wide, 0.0f, wide, 0.0f, narrow, 0.0f, narrow, 0.0f};
        set.labels = {0, 1, 0, 0};
        return set;
    }

    /** @brief Names a set the metric refuses and what the refusal says. */
    struct RefusalCase
    {
        const char* label;                  /**< The name the row prints. */
        std::vector<float> logits;          /**< The logits. */
        std::vector<std::int32_t> labels;   /**< The labels. */
        double temperature;                 /**< The temperature. */
        const char* first;                  /**< A fragment the refusal names. */
        const char* second;                 /**< A second fragment, or an empty text. */
    };

    /** @brief Provides the sets and temperatures the metric refuses. */
    class Small_TrainCalibrationErrorRefusal
        : public ::testing::TestWithParam<RefusalCase>
    {

    };

    /** @brief Returns the error of a set at a temperature, expecting the metric to succeed. */
    double expect_error_of(const LogitSet& set, double temperature)
    {
        const Result<double> error = expected_calibration_error(
            set.logits_span(), set.labels_span(), Support::K_CLASSES, temperature);
        EXPECT_TRUE(SaTest::status_is_ok(error.status()));
        return error.value();
    }
} // namespace

/** @brief Tests that the error of a hand-built set is the value worked out by hand. */
TEST(Small_TrainCalibrationError, TheErrorOfTheHandSetIsTheHandValue)
{
    // Bin 13 holds the two rows at 9/10: |1 right - 1.8| = 0.8. Bin 11 holds the two at 3/4: 0.5.
    const double expected = (0.8 + 0.5) / 4.0;

    // The bound is the sidecar's: the float rounding of the widest margin plus the sums.
    const double bound = K_LARGEST_SLOPE * 2.0 * three_to_one_margin()
                             * TestSupport::unit_roundoff<float>()
                         + static_cast<double>(K_OPERATIONS) * TestSupport::unit_roundoff<double>()
                               * expected;

    EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_error(
        expect_error_of(hand_set(), 1.0), expected, bound, K_WHOLE_BOUND)));
}

/** @brief Tests that a set calibrated exactly has no error. */
TEST(Small_TrainCalibrationError, ACalibratedSetHasNoError)
{
    const double bound = K_LARGEST_SLOPE * three_to_one_margin()
                         * TestSupport::unit_roundoff<float>();

    EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_error(
        expect_error_of(overconfident_groups(1.0, 2), 1.0), 0.0, bound, K_WHOLE_BOUND)));
}

/** @brief Tests that a confidence of exactly 1 lands in the last bin and counts a wrong row. */
TEST(Small_TrainCalibrationError, AConfidenceOfOneIsInTheLastBin)
{
    // exp(-100) is under half a unit of 1, so the confidence is exactly 1 and the gap is 1.
    LogitSet set;
    set.logits = {100.0f, 0.0f};
    set.labels = {1};

    EXPECT_EQ(expect_error_of(set, 1.0), 1.0);
}

/** @brief Tests that dividing the logits by a temperature is the same as scaling them down. */
TEST(Small_TrainCalibrationError, ATemperatureDividesTheLogits)
{
    // Doubling a float is exact, so factor 2 over temperature 2 is factor 1 bit for bit.
    EXPECT_EQ(expect_error_of(overconfident_groups(2.0, 2), 2.0),
              expect_error_of(overconfident_groups(1.0, 2), 1.0));
}

/** @brief Tests that scaling by the fitted temperature lowers the error of overconfident logits. */
TEST(Small_TrainCalibrationError, ScalingByTheFittedTemperatureLowersTheError)
{
    // At factor 2 the confidence is 9/10 against an accuracy of 3/4: an error of 0.15.
    const LogitSet set = overconfident_groups(2.0, 2);
    const double expected_before = 0.9 - 0.75;
    const double bound = K_LARGEST_SLOPE * 2.0 * three_to_one_margin()
                             * TestSupport::unit_roundoff<float>()
                         + static_cast<double>(K_OPERATIONS) * TestSupport::unit_roundoff<double>()
                               * expected_before;

    SA_ASSERT_OK_AND_ASSIGN(
        const double fitted,
        fit_temperature(set.logits_span(), set.labels_span(), Support::K_CLASSES));
    const double before = expect_error_of(set, 1.0);
    const double after = expect_error_of(set, fitted);

    EXPECT_TRUE(TestSupport::is_within(
        TestSupport::measure_error(before, expected_before, bound, K_WHOLE_BOUND)));
    EXPECT_LT(after, before);
}

/** @brief Tests that a set or a temperature that does not fit is refused naming what is wrong. */
TEST_P(Small_TrainCalibrationErrorRefusal, TheMetricRefusesWhatDoesNotFit)
{
    const RefusalCase& row = GetParam();

    SA_EXPECT_FAILURE(
        expected_calibration_error(
            SushiRuntime::span<const float>(row.logits.data(), row.logits.size()),
            SushiRuntime::span<const std::int32_t>(row.labels.data(), row.labels.size()),
            Support::K_CLASSES, row.temperature),
        StatusCode::InvalidDescription, "expected_calibration_error", row.first, row.second);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_TrainCalibrationErrorRefusal,
    ::testing::Values(
        RefusalCase{"NoRow", {}, {}, 1.0, "holds no row", ""},
        RefusalCase{"ALabelPastTheClasses", {1.0f, 2.0f}, {2}, 1.0, "row 0", "label 2"},
        RefusalCase{"ATemperatureOfZero", {1.0f, 2.0f}, {0}, 0.0, "temperature of 0",
                    "finite and positive"},
        RefusalCase{"ANaNTemperature", {1.0f, 2.0f}, {0},
                    std::numeric_limits<double>::quiet_NaN(), "temperature of",
                    "finite and positive"}),
    label_of<RefusalCase>);

/** @brief Tests that the Brier score of the hand set is the value worked out by hand. */
TEST(Small_TrainBrierScore, TheScoreOfTheHandSetIsTheHandValue)
{
    // Rows at 9/10 add 2 * 0.1^2 and 2 * 0.9^2; the two at 3/4 add 2 * 0.25^2 each.
    const double expected = (0.02 + 1.62 + 0.125 + 0.125) / 4.0;
    const LogitSet set = hand_set();

    SA_ASSERT_OK_AND_ASSIGN(
        const double score,
        brier_score(set.logits_span(), set.labels_span(), Support::K_CLASSES));

    // The float rounding of the widest margin, times the slope bound of the score, plus the sums.
    const double bound = 2.0 * three_to_one_margin() * TestSupport::unit_roundoff<float>()
                         + static_cast<double>(K_OPERATIONS)
                               * TestSupport::unit_roundoff<double>() * expected;
    EXPECT_TRUE(TestSupport::is_within(
        TestSupport::measure_error(score, expected, bound, K_WHOLE_BOUND)));
}

/** @brief Tests that a temperature dividing the logits is a smaller scale of them, exactly. */
TEST(Small_TrainBrierScore, ATemperatureDividesTheLogits)
{
    const LogitSet doubled = overconfident_groups(2.0, 2);
    const LogitSet plain = overconfident_groups(1.0, 2);

    SA_ASSERT_OK_AND_ASSIGN(const double divided,
                            brier_score(doubled.logits_span(), doubled.labels_span(),
                                        Support::K_CLASSES, 2.0));
    SA_ASSERT_OK_AND_ASSIGN(
        const double reference,
        brier_score(plain.logits_span(), plain.labels_span(), Support::K_CLASSES));

    EXPECT_EQ(divided, reference);
}

/** @brief Tests that the score refuses a set that does not fit, naming itself. */
TEST(Small_TrainBrierScore, ASetThatDoesNotFitIsRefused)
{
    const std::vector<float> logits = {1.0f, 2.0f};
    const std::vector<std::int32_t> labels = {2};

    SA_EXPECT_FAILURE(
        brier_score(SushiRuntime::span<const float>(logits.data(), logits.size()),
                    SushiRuntime::span<const std::int32_t>(labels.data(), labels.size()),
                    Support::K_CLASSES),
        StatusCode::InvalidDescription, "brier_score", "label 2");
}
