/**************************************************************************/
/* batch_norm_folds.cpp                                                   */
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
 * @file batch_norm_folds.cpp
 * @brief Implements the folds of batch normalisation: its statistics and its gradient sums.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/graph_kernels.hpp>

#include <algorithm>
#include <cstddef>

#include <SushiBLAS/arithmetic/safe_math.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_set.hpp>

#include "channel_fold.hpp"
#include "norm_activation.hpp"

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            using SushiBLAS::operand_address;
            using SushiBLAS::OperandBinding;
            using SushiRuntime::BoundOperands;

            /** @brief Folds each channel into its mean, its variance and its inverse deviation. */
            struct StatisticsFold
            {
                std::size_t channels = 0;   /**< The extent of the innermost axis. */
                double inverse_rows = 0.0;  /**< One over the values of a channel. */
                double epsilon = 0.0;       /**< What inv_std adds to the variance. */
                OperandBinding x;           /**< The input. */
                OperandBinding mean;        /**< Receives the means. */
                OperandBinding variance;    /**< Receives the biased variances. */
                OperandBinding inv_std;     /**< Receives `1 / sqrt(variance + epsilon)`. */

                /** @brief Returns what reads a value and its square. */
                template<typename T, typename W>
                [[nodiscard]] auto open(const BoundOperands& operands) const
                {
                    const T* const values = operand_address<const T>(operands, x);
                    return [values, width = channels](std::size_t channel, std::size_t row)
                    {
                        using Sum = decltype(W{}.first.high);
                        const Sum value = static_cast<Sum>(values[row * width + channel]);
                        return W{{value, Sum(0)}, exact_product(value, value)};
                    };
                }

                /** @brief Returns what turns the two sums of a channel into its statistics. */
                template<typename T, typename W>
                [[nodiscard]] auto store(const BoundOperands& operands) const
                {
                    using Sum = decltype(W{}.first.high);
                    T* const means = operand_address<T>(operands, mean);
                    T* const variances = operand_address<T>(operands, variance);
                    T* const inverses = operand_address<T>(operands, inv_std);
                    const Sum high = static_cast<Sum>(inverse_rows);
                    const DoubleWord<Sum> share{
                        high, static_cast<Sum>(inverse_rows - static_cast<double>(high))};
                    const T stabiliser = static_cast<T>(epsilon);

                    return [=](std::size_t channel, const W& sums)
                    {
                        const DoubleWord<Sum> average = multiply(sums.first, share);
                        const DoubleWord<Sum> square = multiply(average, average);
                        const DoubleWord<Sum> spread =
                            add(multiply(sums.second, share), {-square.high, -square.low});

                        // Rounding may leave the spread of equal values a little below zero.
                        const T kept = static_cast<T>(spread.high < Sum(0) ? Sum(0) : spread.high);
                        means[channel] = static_cast<T>(average.high);
                        variances[channel] = kept;
                        inverses[channel] =
                            T(1) / SushiBLAS::Dispatch::safe_sqrt(T(kept + stabiliser));
                    };
                }
            };

            /**
             * @brief Folds each channel into the gradients of its shift and its scale.
             * @tparam Activation What follows the normalisation; its slope scales each term.
             */
            template<typename Activation>
            struct GradientFold
            {
                std::size_t channels = 0; /**< The extent of the innermost axis. */
                Activation activation;    /**< What follows the normalisation. */
                OperandBinding dy;        /**< The gradient of the activation's result. */
                OperandBinding x;         /**< The input. */
                OperandBinding gamma;     /**< The scales. */
                OperandBinding beta;      /**< The shifts; absent without an activation. */
                OperandBinding mean;      /**< The means. */
                OperandBinding inv_std;   /**< The inverse deviations. */
                OperandBinding dgamma;    /**< Receives the gradients of the scales. */
                OperandBinding dbeta;     /**< Receives the gradients of the shifts. */

                /** @brief Returns what reads a gradient and its product with the input. */
                template<typename T, typename W>
                [[nodiscard]] auto open(const BoundOperands& operands) const
                {
                    const T* const gradients = operand_address<const T>(operands, dy);
                    const T* const values = operand_address<const T>(operands, x);
                    const T* const scales = operand_address<const T>(operands, gamma);
                    const T* const shifts = operand_address<const T>(operands, beta);
                    const T* const means = operand_address<const T>(operands, mean);
                    const T* const inverses = operand_address<const T>(operands, inv_std);
                    const Activation behind = activation;

                    return [=, width = channels](std::size_t channel, std::size_t row)
                    {
                        using Sum = decltype(W{}.first.high);
                        const std::size_t at = row * width + channel;
                        const T centred = values[at] - means[channel];
                        T gradient = gradients[at];
                        if constexpr (Activation::K_READS_INPUT)
                            gradient *= behind.slope(T(
                                centred * T(scales[channel] * inverses[channel])
                                + shifts[channel]));

                        const Sum term = static_cast<Sum>(gradient);
                        const Sum normalised =
                            static_cast<Sum>(centred) * static_cast<Sum>(inverses[channel]);
                        return W{{term, Sum(0)}, {term * normalised, Sum(0)}};
                    };
                }

                /** @brief Returns what writes the two sums of a channel. */
                template<typename T, typename W>
                [[nodiscard]] auto store(const BoundOperands& operands) const
                {
                    T* const scales = operand_address<T>(operands, dgamma);
                    T* const shifts = operand_address<T>(operands, dbeta);
                    return [=](std::size_t channel, const W& sums)
                    {
                        shifts[channel] = static_cast<T>(sums.first.high);
                        scales[channel] = static_cast<T>(sums.second.high);
                    };
                }
            };
        } // namespace

        void record_batchnorm_statistics(SushiBLAS::TaskRecorder& recorder,
                                         const SushiBLAS::Tensor& x, double epsilon,
                                         SushiBLAS::Tensor& mean, SushiBLAS::Tensor& variance,
                                         SushiBLAS::Tensor& inv_std, const char* task_name,
                                         SushiRuntime::OperationID op_id)
        {
            const ChannelExtents extents = channel_extents(x);
            SushiBLAS::OperandSet operands;
            operands.reads(x).writes(mean).writes(variance).writes(inv_std);

            StatisticsFold fold;
            fold.channels = extents.channels;
            fold.inverse_rows = 1.0 / static_cast<double>(extents.rows);
            fold.epsilon = epsilon;
            fold.x = operands.bind(x);
            fold.mean = operands.bind(mean);
            fold.variance = operands.bind(variance);
            fold.inv_std = operands.bind(inv_std);
            record_channel_fold(recorder, x, operands, fold, task_name, op_id);
        }

        void record_batchnorm_gradient_sums(SushiBLAS::TaskRecorder& recorder,
                                            const SushiBLAS::Tensor& dy,
                                            const SushiBLAS::Tensor& x,
                                            const BatchNormTerms& terms,
                                            SushiBLAS::Tensor& dgamma, SushiBLAS::Tensor& dbeta,
                                            const char* task_name,
                                            SushiRuntime::OperationID op_id)
        {
            with_activation(terms.activation, [&](auto activation)
            {
                SushiBLAS::OperandSet operands;
                operands.reads(dy).reads(x).reads(terms.gamma).reads(terms.mean);
                operands.reads(terms.inv_std).writes(dgamma).writes(dbeta);

                GradientFold<decltype(activation)> fold;
                fold.channels = channel_extents(x).channels;
                fold.activation = activation;
                fold.dy = operands.bind(dy);
                fold.x = operands.bind(x);
                fold.gamma = operands.bind(terms.gamma);
                fold.mean = operands.bind(terms.mean);
                fold.inv_std = operands.bind(terms.inv_std);
                fold.dgamma = operands.bind(dgamma);
                fold.dbeta = operands.bind(dbeta);
                if constexpr (decltype(activation)::K_READS_INPUT)
                {
                    operands.reads(*terms.beta);
                    fold.beta = operands.bind(*terms.beta);
                }
                record_channel_fold(recorder, x, operands, fold, task_name, op_id);
            });
        }
    } // namespace DeviceKernels
} // namespace SushiAI
