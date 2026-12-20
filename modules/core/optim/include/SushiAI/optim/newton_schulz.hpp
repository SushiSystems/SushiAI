/**************************************************************************/
/* newton_schulz.hpp                                                      */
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
 * @file newton_schulz.hpp
 * @brief Declares the recorded Newton-Schulz iteration that orthogonalises a matrix.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <vector>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/failure/result.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Holds how many rounds a NewtonSchulz made without a schedule records. */
        inline constexpr std::size_t K_NEWTON_SCHULZ_STEPS = 5;

        /** @brief Holds how many tasks one round records. */
        inline constexpr std::size_t K_NEWTON_SCHULZ_TASKS_PER_STEP = 5;

        /** @brief Holds the coefficient of X in X <- a X + (b A + c A A) X, with A = X X^T. */
        inline constexpr double K_NEWTON_SCHULZ_A = 3.4445;

        /** @brief Holds the coefficient of A in the same iteration. */
        inline constexpr double K_NEWTON_SCHULZ_B = -4.7750;

        /** @brief Holds the coefficient of A A in the same iteration. */
        inline constexpr double K_NEWTON_SCHULZ_C = 2.0315;

        /**
         * @struct IterationCoefficients
         * @brief The coefficients of one round of X <- a X + (b A + c A A) X, with A = X X^T.
         */
        struct IterationCoefficients
        {
            /** @brief The coefficient of X. */
            double a = 0.0;

            /** @brief The coefficient of A X. */
            double b = 0.0;

            /** @brief The coefficient of A A X. */
            double c = 0.0;
        };

        /**
         * @class NewtonSchulz
         * @brief Records the quintic iteration that moves the singular values of a matrix to 1.
         *
         * The Gram matrix is taken over the shorter side, so its size is the smaller extent.
         */
        class NewtonSchulz final
        {
            public:
                /**
                 * @brief Allocates the scratch of the iteration over a matrix like @p matrix.
                 * @param matrix A rank-2 float32 or float64 tensor; only its description is read.
                 * @return The iteration, InvalidDescription for another rank or element type, or
                 *         the failure of an allocation.
                 */
                [[nodiscard]] static Result<NewtonSchulz> make(
                    SushiBLAS::Engine& engine, const SushiBLAS::Tensor& matrix) noexcept;

                /**
                 * @brief Allocates the scratch of the rounds @p schedule states.
                 * @param matrix A rank-2 float32 or float64 tensor; only its description is read.
                 * @param schedule One entry per round, in the order the rounds run.
                 * @return The iteration, InvalidDescription for no round and for another rank
                 *         or element type, or the failure of an allocation.
                 */
                [[nodiscard]] static Result<NewtonSchulz> make(
                    SushiBLAS::Engine& engine, const SushiBLAS::Tensor& matrix,
                    std::vector<IterationCoefficients> schedule) noexcept;

                /**
                 * @brief Records the iteration over @p matrix; the result lands in result().
                 * @param matrix A matrix of the description make() was given, whose largest
                 *               singular value is at most 1; the iteration writes over it.
                 * @return The number of tasks recorded, which is task_count().
                 */
                std::size_t record(SushiBLAS::TaskRecorder& recorder, SushiBLAS::Tensor& matrix);

                /** @brief Returns how many rounds record() records. */
                [[nodiscard]] std::size_t round_count() const noexcept { return schedule_.size(); }

                /** @brief Returns how many tasks record() records. */
                [[nodiscard]] std::size_t task_count() const noexcept;

                /** @brief Returns the tensor that holds the result once the recorded tasks ran. */
                SushiBLAS::Tensor& result() noexcept { return other_; }

            private:
                /** @brief Takes the scratch make() allocated and the rounds it was given. */
                NewtonSchulz(SushiBLAS::Tensor other, SushiBLAS::Tensor gram,
                             SushiBLAS::Tensor polynomial, bool tall,
                             std::vector<IterationCoefficients> schedule) noexcept;

                /** @brief The second matrix the iterations alternate with; holds the result. */
                SushiBLAS::Tensor other_;
                /** @brief A, the Gram matrix over the shorter side. */
                SushiBLAS::Tensor gram_;
                /** @brief b A + c A A. */
                SushiBLAS::Tensor polynomial_;
                /** @brief Whether the matrix has more rows than columns. */
                bool tall_ = false;

                /** @brief The coefficients of every round, in order; never empty. */
                std::vector<IterationCoefficients> schedule_;
        };

    } // namespace Optim
} // namespace SushiAI
