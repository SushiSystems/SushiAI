/**************************************************************************/
/* newton_schulz.cpp                                                      */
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
 * @file newton_schulz.cpp
 * @brief Implements the recorded Newton-Schulz iteration that orthogonalises a matrix.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/newton_schulz.hpp>

#include <algorithm>
#include <cstdint>
#include <utility>
#include <SushiBLAS/blas/blas.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace Optim
    {
        Result<NewtonSchulz> NewtonSchulz::make(SushiBLAS::Engine& engine,
                                                const SushiBLAS::Tensor& matrix) noexcept
        {
            SA_TRY_ASSIGN(std::vector<IterationCoefficients> schedule,
                          Detail::guard_value(Detail::SeamPhase::Allocate, []()
            {
                return std::vector<IterationCoefficients>(
                    K_NEWTON_SCHULZ_STEPS,
                    IterationCoefficients{K_NEWTON_SCHULZ_A, K_NEWTON_SCHULZ_B,
                                          K_NEWTON_SCHULZ_C});
            }));

            return make(engine, matrix, std::move(schedule));
        }

        Result<NewtonSchulz> NewtonSchulz::make(
            SushiBLAS::Engine& engine, const SushiBLAS::Tensor& matrix,
            std::vector<IterationCoefficients> schedule) noexcept
        {
            SA_FAIL_IF(schedule.empty(), StatusCode::InvalidDescription,
                       "A Newton-Schulz iteration runs at least one round; its schedule is "
                       "empty");
            SA_FAIL_IF(matrix.rank != 2, StatusCode::InvalidDescription,
                       "A Newton-Schulz iteration orthogonalises a matrix; the tensor has rank {}",
                       matrix.rank);
            SA_FAIL_IF(matrix.dtype != DType::Float32 && matrix.dtype != DType::Float64,
                       StatusCode::InvalidDescription,
                       "A Newton-Schulz iteration runs on a float32 or float64 matrix; the "
                       "tensor is {}",
                       dtype_name(matrix.dtype));
            const int64_t rows = matrix.shape[0];
            const int64_t columns = matrix.shape[1];
            const int64_t side = std::min(rows, columns);
            SA_TRY_ASSIGN(SushiBLAS::Tensor other, allocate_like(engine, matrix));
            SA_TRY_ASSIGN(SushiBLAS::Tensor gram,
                          allocate_tensor(engine, Shape{side, side}, matrix.dtype));
            SA_TRY_ASSIGN(SushiBLAS::Tensor polynomial,
                          allocate_tensor(engine, Shape{side, side}, matrix.dtype));
            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return NewtonSchulz(std::move(other), std::move(gram), std::move(polynomial),
                                    rows > columns, std::move(schedule));
            });
        }

        NewtonSchulz::NewtonSchulz(SushiBLAS::Tensor other, SushiBLAS::Tensor gram,
                                   SushiBLAS::Tensor polynomial, bool tall,
                                   std::vector<IterationCoefficients> schedule) noexcept
            : other_(std::move(other)), gram_(std::move(gram)),
              polynomial_(std::move(polynomial)), tall_(tall), schedule_(std::move(schedule))
        {

        }

        std::size_t NewtonSchulz::task_count() const noexcept
        {
            // An even count ends in the caller's matrix, which one more task copies over.
            return schedule_.size() * K_NEWTON_SCHULZ_TASKS_PER_STEP
                 + (schedule_.size() % 2 == 0 ? 1 : 0);
        }

        std::size_t NewtonSchulz::record(SushiBLAS::TaskRecorder& recorder,
                                         SushiBLAS::Tensor& matrix)
        {
            SA_FATAL_IF(matrix.rank != 2 || matrix.shape[0] != other_.shape[0]
                            || matrix.shape[1] != other_.shape[1] || matrix.dtype != other_.dtype,
                        "This Newton-Schulz iteration was made for a {} x {} matrix of {} and "
                        "was handed another",
                        other_.shape[0], other_.shape[1], dtype_name(other_.dtype));
            using SushiBLAS::Core::Transpose;
            SushiBLAS::BLASOps blas(recorder);
            SushiBLAS::Tensor* current = &matrix;
            SushiBLAS::Tensor* next = &other_;
            for (const IterationCoefficients& coefficients : schedule_)
            {
                // A tall matrix takes its Gram matrix over the columns, X^T X.
                if (tall_)
                    blas.gemm(*current, *current, gram_, Transpose::Trans, Transpose::NoTrans);
                else
                    blas.gemm(*current, *current, gram_, Transpose::NoTrans, Transpose::Trans);
                blas.copy(gram_, polynomial_);
                blas.gemm(gram_, gram_, polynomial_, Transpose::NoTrans, Transpose::NoTrans,
                          coefficients.c, coefficients.b);
                blas.copy(*current, *next);
                // The polynomial multiplies from the side the Gram matrix was taken over.
                if (tall_)
                    blas.gemm(*current, polynomial_, *next, Transpose::NoTrans,
                              Transpose::NoTrans, 1.0, coefficients.a);
                else
                    blas.gemm(polynomial_, *current, *next, Transpose::NoTrans,
                              Transpose::NoTrans, 1.0, coefficients.a);
                std::swap(current, next);
            }
            if (current != &other_)
                blas.copy(*current, other_);

            return task_count();
        }

    } // namespace Optim
} // namespace SushiAI
