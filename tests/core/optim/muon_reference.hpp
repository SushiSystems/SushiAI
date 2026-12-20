/**************************************************************************/
/* muon_reference.hpp                                                     */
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
 * @file muon_reference.hpp
 * @brief Declares the double-precision reference of a Muon direction that the tests share.
 * @author Mustafa Garip
 */

#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace SushiAI
{
    /** @brief Holds what the tests of the Muon units share. */
    namespace MuonTest
    {
        /**
         * @struct Matrix
         * @brief A matrix of doubles in row-major order.
         */
        struct Matrix
        {
            std::size_t rows = 0;       /**< The number of rows. */
            std::size_t columns = 0;    /**< The number of columns. */
            std::vector<double> values; /**< rows * columns elements, row after row. */
        };

        /** @brief Returns the transpose of @p matrix. */
        inline Matrix transposed(const Matrix& matrix)
        {
            Matrix result{matrix.columns, matrix.rows,
                          std::vector<double>(matrix.values.size(), 0.0)};
            for (std::size_t row = 0; row < matrix.rows; ++row)
                for (std::size_t column = 0; column < matrix.columns; ++column)
                    result.values[column * matrix.rows + row] =
                        matrix.values[row * matrix.columns + column];
            return result;
        }

        /** @brief Returns the product @p left times @p right. */
        inline Matrix product(const Matrix& left, const Matrix& right)
        {
            Matrix result{left.rows, right.columns,
                          std::vector<double>(left.rows * right.columns, 0.0)};
            for (std::size_t row = 0; row < left.rows; ++row)
                for (std::size_t inner = 0; inner < left.columns; ++inner)
                    for (std::size_t column = 0; column < right.columns; ++column)
                        result.values[row * right.columns + column] +=
                            left.values[row * left.columns + inner]
                            * right.values[inner * right.columns + column];
            return result;
        }

        /**
         * @struct Triple
         * @brief The coefficients of one round of X <- a X + (b A + c A A) X, with A = X X^T.
         */
        struct Triple
        {
            double a = 0.0; /**< The coefficient of X. */
            double b = 0.0; /**< The coefficient of A X. */
            double c = 0.0; /**< The coefficient of A A X. */
        };

        /** @brief Holds what the reference of Polar Express divides its start and triples by. */
        constexpr double K_POLAR_SAFETY = 1.01;

        /**
         * @brief Returns the rounds of @p schedule applied to @p start, one after the other.
         * @param start A matrix whose largest singular value is at most 1; a tall one is
         *              iterated as its transpose, as the published rule states it.
         */
        inline Matrix iterated(const Matrix& start, const std::vector<Triple>& schedule)
        {
            const bool tall = start.rows > start.columns;
            Matrix x = tall ? transposed(start) : start;

            for (const Triple& round : schedule)
            {
                const Matrix gram = product(x, transposed(x));
                const Matrix squared = product(gram, gram);
                Matrix polynomial = gram;

                for (std::size_t i = 0; i < gram.values.size(); ++i)
                    polynomial.values[i] = round.b * gram.values[i] + round.c * squared.values[i];

                const Matrix moved = product(polynomial, x);

                for (std::size_t i = 0; i < x.values.size(); ++i)
                    x.values[i] = round.a * x.values[i] + moved.values[i];
            }

            return tall ? transposed(x) : x;
        }

        /** @brief Returns @p rounds rounds of the static Newton-Schulz coefficients. */
        inline std::vector<Triple> newton_schulz(std::size_t rounds)
        {
            return std::vector<Triple>(rounds, Triple{3.4445, -4.7750, 2.0315});
        }

        /** @brief Returns five steps of X <- 3.4445 X + (-4.7750 A + 2.0315 A A) X, A = X X^T. */
        inline Matrix orthogonalised(const Matrix& start)
        {
            return iterated(start, newton_schulz(5));
        }

        /**
         * @brief Returns the first @p rounds triples of Polar Express as its reference lists
         *        them: each of the first seven divided by 1.01, 1.01^3 and 1.01^5, and the
         *        eighth, (1.875, -1.25, 0.375), repeated from then on.
         */
        inline std::vector<Triple> polar_express(std::size_t rounds)
        {
            const std::vector<Triple> stated{
                Triple{8.28721201814563, -23.595886519098837, 17.300387312530933},
                Triple{4.107059111542203, -2.9478499167379106, 0.5448431082926601},
                Triple{3.9486908534822946, -2.908902115962949, 0.5518191394370137},
                Triple{3.3184196573706015, -2.488488024314874, 0.51004894012372},
                Triple{2.300652019954817, -1.6689039845747493, 0.4188073119525673},
                Triple{1.891301407787398, -1.2679958271945868, 0.37680408948524835},
                Triple{1.8750014808534479, -1.2500016453999487, 0.3750001645474248},
            };
            std::vector<Triple> schedule;

            for (std::size_t round = 0; round < rounds; ++round)
            {
                if (round < stated.size())
                    schedule.push_back(Triple{stated[round].a / K_POLAR_SAFETY,
                                              stated[round].b / std::pow(K_POLAR_SAFETY, 3),
                                              stated[round].c / std::pow(K_POLAR_SAFETY, 5)});
                else
                    schedule.push_back(Triple{1.875, -1.25, 0.375});
            }

            return schedule;
        }

        /** @brief Returns @p matrix with every element divided by @p divisor. */
        inline Matrix divided(Matrix matrix, double divisor)
        {
            for (double& value : matrix.values)
                value /= divisor;

            return matrix;
        }

        /** @brief Returns @p values divided by their Euclidean norm plus @p epsilon. */
        inline std::vector<double> normalised(std::vector<double> values, double epsilon)
        {
            double squares = 0.0;
            for (const double value : values)
                squares += value * value;
            const double length = std::sqrt(squares) + epsilon;
            for (double& value : values)
                value /= length;
            return values;
        }

        /** @brief Returns @p left times @p left_weight plus @p right times @p right_weight. */
        inline std::vector<double> blended(const std::vector<double>& left, double left_weight,
                                           const std::vector<double>& right, double right_weight)
        {
            std::vector<double> result(left.size(), 0.0);
            for (std::size_t i = 0; i < left.size(); ++i)
                result[i] = left[i] * left_weight + right[i] * right_weight;
            return result;
        }


        /**
         * @struct MuonRule
         * @brief The hyperparameters of one step of the published Muon rule.
         */
        struct MuonRule
        {
            double rate = 0.0;      /**< The step size. */
            double momentum = 0.0;  /**< The momentum coefficient. */
            bool nesterov = true;   /**< Whether the look-ahead is orthogonalised. */
            double decay = 0.0;     /**< The decoupled weight decay. */
            double scale = 1.0;     /**< The factor on the orthogonalised direction. */
            double epsilon = 0.0;   /**< What is added to the norm before the division. */
            double safety = 1.0;    /**< What the normalised start is divided by. */
            std::vector<Triple> schedule; /**< The rounds the start is iterated through. */
        };

        /**
         * @struct MuonSlot
         * @brief One matrix parameter under the published Muon rule, in double.
         */
        struct MuonSlot
        {
            std::size_t rows = 0;         /**< The rows of the matrix. */
            std::size_t columns = 0;      /**< The columns of the matrix. */
            std::vector<double> theta;    /**< The parameter. */
            std::vector<double> momentum; /**< The momentum. */

            /** @brief Applies one step of @p rule to the slot from @p gradient. */
            void step(const std::vector<double>& gradient, const MuonRule& rule)
            {
                const double beta = rule.momentum;
                momentum = blended(momentum, beta, gradient, 1.0 - beta);

                const std::vector<double> staged =
                    rule.nesterov ? blended(momentum, beta, gradient, 1.0 - beta) : momentum;
                const Matrix start =
                    divided(Matrix{rows, columns, normalised(staged, rule.epsilon)}, rule.safety);
                const Matrix direction = iterated(start, rule.schedule);

                theta = blended(theta, 1.0 - rule.rate * rule.decay, direction.values,
                                -rule.rate * rule.scale);
            }
        };

        /** @brief Returns a slot of @p rows by @p columns ones with its momentum at zero. */
        inline MuonSlot muon_slot(std::size_t rows, std::size_t columns)
        {
            MuonSlot slot;
            slot.rows = rows;
            slot.columns = columns;
            slot.theta.assign(rows * columns, 1.0);
            slot.momentum.assign(rows * columns, 0.0);

            return slot;
        }
    } // namespace MuonTest
} // namespace SushiAI
