/**************************************************************************/
/* test_newton_schulz.cpp                                                 */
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
 * @file test_newton_schulz.cpp
 * @brief Tests what NewtonSchulz::make() refuses and the matrix its recorded iteration leaves.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/newton_schulz.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <tolerance.hpp>

#include "muon_reference.hpp"

using namespace SushiAI;
using Optim::NewtonSchulz;
namespace SaTest = SushiAI::Test;

namespace
{
    /**
     * @brief Bounds the error of a float32 result: a step multiplies an error by at most 3.4445,
     * so five steps by less than 512, and each adds fewer than eight unit roundoffs of float.
     */
    constexpr double K_ITERATION_TOLERANCE = 4096.0 * TestSupport::unit_roundoff<float>();

    /** @brief Provides the host backend and the run of one iteration. */
    class NewtonSchulzTest
    {
        protected:
            /** @brief Returns a matrix of @p rows by @p columns that holds @p values. */
            SushiBLAS::Tensor make_matrix(int64_t rows, int64_t columns,
                                          const std::vector<double>& values,
                                          DType dtype = DType::Float32)
            {
                Result<SushiBLAS::Tensor> matrix =
                    allocate_tensor(backend.engine(), Shape{rows, columns}, dtype);
                EXPECT_TRUE(matrix.status().is_ok());
                SaTest::write_tensor(matrix.value(), values);
                return std::move(matrix).value();
            }

            /**
             * @brief Runs the iteration over @p matrix and returns the values of its result.
             * @param recorded Receives the number of tasks the iteration reports.
             */
            std::vector<double> iterate(SushiBLAS::Tensor& matrix, std::size_t& recorded)
            {
                Result<NewtonSchulz> iteration = NewtonSchulz::make(backend.engine(), matrix);
                EXPECT_TRUE(iteration.status().is_ok());
                SA_EXPECT_OK(SushiAI::Detail::record_and_run(
                    backend, [&](SushiBLAS::TaskRecorder& recorder) -> Status
                {
                    recorded = iteration.value().record(recorder, matrix);
                    return Status();
                }));
                return SaTest::read_tensor(iteration.value().result());
            }

            /**
             * @brief Runs the rounds of @p triples over @p matrix and returns its result.
             * @param recorded Receives the number of tasks the iteration reports.
             */
            std::vector<double> iterate_with(SushiBLAS::Tensor& matrix,
                                             const std::vector<MuonTest::Triple>& triples,
                                             std::size_t& recorded)
            {
                std::vector<Optim::IterationCoefficients> schedule;

                for (const MuonTest::Triple& triple : triples)
                    schedule.push_back(Optim::IterationCoefficients{triple.a, triple.b, triple.c});

                Result<NewtonSchulz> iteration =
                    NewtonSchulz::make(backend.engine(), matrix, std::move(schedule));
                EXPECT_TRUE(iteration.status().is_ok());
                EXPECT_EQ(iteration.value().round_count(), triples.size());

                SA_EXPECT_OK(SushiAI::Detail::record_and_run(
                    backend, [&](SushiBLAS::TaskRecorder& recorder) -> Status
                {
                    recorded = iteration.value().record(recorder, matrix);
                    return Status();
                }));
                EXPECT_EQ(recorded, iteration.value().task_count());

                return SaTest::read_tensor(iteration.value().result());
            }

            /** @brief Holds the host adapter the iteration allocates from and runs on. */
            HostExecutionBackend backend;
    };

    /** @brief Provides the host backend to the cases that take no row. */
    class Small_NewtonSchulz : public NewtonSchulzTest, public ::testing::Test
    {
    };

    /** @brief Names one matrix by its extents and its elements. */
    struct MatrixRow
    {
        const char* name;           /**< What the row is called in a test's name. */
        int64_t rows;               /**< The number of rows. */
        int64_t columns;            /**< The number of columns. */
        std::vector<double> values; /**< The elements, row after row; the norm is below 1. */
    };

    /** @brief Provides the host backend to each matrix row. */
    class Small_NewtonSchulzShape : public NewtonSchulzTest,
                                    public ::testing::TestWithParam<MatrixRow>
    {
    };

    /** @brief Names a row's test by the row's own name. */
    std::string matrix_row_name(const ::testing::TestParamInfo<MatrixRow>& info)
    {
        return info.param.name;
    }

    /**
     * @brief Bounds the error of a float64 result after at most nine rounds of Polar Express.
     * A round sums terms below 48 over at most eight products, so it rounds within 512 unit
     * roundoffs, and the rounds after it multiply that by less than 2000 in all: 512 * 2000
     * is below 2097152.
     */
    constexpr double K_SCHEDULE_TOLERANCE = 2097152.0 * TestSupport::unit_roundoff<double>();

    /** @brief Names a matrix and how many rounds of Polar Express run over it. */
    struct ScheduleRow
    {
        const char* name;           /**< What the row is called in a test's name. */
        int64_t rows;               /**< The number of rows. */
        int64_t columns;            /**< The number of columns. */
        std::vector<double> values; /**< The elements, row after row; the norm is below 1. */
        std::size_t rounds;         /**< How many rounds run. */
        std::size_t tasks;          /**< How many tasks the rounds record. */
    };

    /** @brief Provides the host backend to each schedule row. */
    class Small_NewtonSchulzSchedule : public NewtonSchulzTest,
                                       public ::testing::TestWithParam<ScheduleRow>
    {

    };

    /** @brief Names a row's test by the row's own name. */
    std::string schedule_row_name(const ::testing::TestParamInfo<ScheduleRow>& info)
    {
        return info.param.name;
    }
} // namespace

/** @brief Tests that the result follows the published quintic iteration computed in double. */
TEST_P(Small_NewtonSchulzShape, TheResultFollowsTheQuinticIteration)
{
    const MatrixRow& row = GetParam();
    SushiBLAS::Tensor matrix = make_matrix(row.rows, row.columns, row.values);
    const MuonTest::Matrix expected = MuonTest::orthogonalised(
        MuonTest::Matrix{static_cast<std::size_t>(row.rows),
                         static_cast<std::size_t>(row.columns), row.values});

    std::size_t recorded = 0;
    const std::vector<double> result = iterate(matrix, recorded);

    EXPECT_THAT(result, ::testing::Pointwise(::testing::DoubleNear(K_ITERATION_TOLERANCE),
                                             expected.values));
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_NewtonSchulzShape,
    ::testing::Values(MatrixRow{"Wide", 2, 3, {0.3, -0.1, 0.2, 0.05, 0.4, -0.25}},
                      MatrixRow{"Tall", 3, 2, {0.3, -0.1, 0.2, 0.05, 0.4, -0.25}},
                      MatrixRow{"Square", 2, 2, {0.5, 0.1, -0.2, 0.3}}),
    matrix_row_name);

/** @brief Tests that a tensor of a rank other than two is refused. */
TEST_F(Small_NewtonSchulz, ATensorOfAnotherRankIsRefused)
{
    SA_ASSERT_OK_AND_ASSIGN(const SushiBLAS::Tensor vector,
                            allocate_tensor(backend.engine(), Shape{6}, DType::Float32));

    SA_EXPECT_FAILURE(NewtonSchulz::make(backend.engine(), vector),
                      StatusCode::InvalidDescription, "rank 1");
}

/** @brief Tests that a matrix of an integer element type is refused. */
TEST_F(Small_NewtonSchulz, AnIntegerMatrixIsRefused)
{
    SA_ASSERT_OK_AND_ASSIGN(const SushiBLAS::Tensor matrix,
                            allocate_tensor(backend.engine(), Shape{2, 3}, DType::Int32));

    SA_EXPECT_FAILURE(NewtonSchulz::make(backend.engine(), matrix),
                      StatusCode::InvalidDescription, "float32 or float64");
}

/** @brief Tests that the iteration reports five tasks for each of its five steps. */
TEST_F(Small_NewtonSchulz, TheIterationReportsFiveTasksAStep)
{
    SushiBLAS::Tensor matrix = make_matrix(2, 2, {0.5, 0.1, -0.2, 0.3});

    std::size_t recorded = 0;
    iterate(matrix, recorded);

    EXPECT_EQ(recorded, 25u);
}

/** @brief Tests that a float64 matrix is iterated in its own element type. */
TEST_F(Small_NewtonSchulz, AFloat64MatrixIsIteratedInFloat64)
{
    const std::vector<double> values{0.5, 0.1, -0.2, 0.3};
    SushiBLAS::Tensor matrix = make_matrix(2, 2, values, DType::Float64);
    const MuonTest::Matrix expected =
        MuonTest::orthogonalised(MuonTest::Matrix{2, 2, values});

    std::size_t recorded = 0;
    const std::vector<double> result = iterate(matrix, recorded);

    const double tolerance = 4096.0 * TestSupport::unit_roundoff<double>();
    EXPECT_THAT(result,
                ::testing::Pointwise(::testing::DoubleNear(tolerance), expected.values));
}

/** @brief Tests that the rounds of a schedule run in order, each with its own coefficients. */
TEST_P(Small_NewtonSchulzSchedule, TheResultFollowsTheRoundsOfTheSchedule)
{
    const ScheduleRow& row = GetParam();
    SushiBLAS::Tensor matrix = make_matrix(row.rows, row.columns, row.values, DType::Float64);
    const std::vector<MuonTest::Triple> triples = MuonTest::polar_express(row.rounds);
    const MuonTest::Matrix expected = MuonTest::iterated(
        MuonTest::Matrix{static_cast<std::size_t>(row.rows),
                         static_cast<std::size_t>(row.columns), row.values},
        triples);

    std::size_t recorded = 0;
    const std::vector<double> result = iterate_with(matrix, triples, recorded);

    EXPECT_THAT(result, ::testing::Pointwise(::testing::DoubleNear(K_SCHEDULE_TOLERANCE),
                                             expected.values));
    EXPECT_EQ(recorded, row.tasks);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_NewtonSchulzSchedule,
    ::testing::Values(
        ScheduleRow{"OneRoundWide", 2, 3, {0.3, -0.1, 0.2, 0.05, 0.4, -0.25}, 1, 5},
        ScheduleRow{"TwoRoundsTall", 3, 2, {0.3, -0.1, 0.2, 0.05, 0.4, -0.25}, 2, 11},
        ScheduleRow{"EightRoundsWide", 2, 3, {0.3, -0.1, 0.2, 0.05, 0.4, -0.25}, 8, 41},
        ScheduleRow{"NineRoundsSquare", 2, 2, {0.5, 0.1, -0.2, 0.3}, 9, 45}),
    schedule_row_name);

/** @brief Tests that a schedule of no round is refused. */
TEST_F(Small_NewtonSchulz, AScheduleOfNoRoundIsRefused)
{
    SA_ASSERT_OK_AND_ASSIGN(const SushiBLAS::Tensor matrix,
                            allocate_tensor(backend.engine(), Shape{2, 3}, DType::Float32));

    SA_EXPECT_FAILURE(NewtonSchulz::make(backend.engine(), matrix,
                                         std::vector<Optim::IterationCoefficients>()),
                      StatusCode::InvalidDescription, "at least one round");
}
