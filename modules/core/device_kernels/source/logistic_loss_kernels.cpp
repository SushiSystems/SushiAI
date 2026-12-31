/**************************************************************************/
/* logistic_loss_kernels.cpp                                              */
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
 * @file logistic_loss_kernels.cpp
 * @brief Implements the sum of logistic cross entropies and its gradient.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/detection_loss_kernels.hpp>

#include <cstddef>

#include <sycl/sycl.hpp>

#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/functor_map/read_binding.hpp>
#include <SushiBLAS/functor_map/write_binding.hpp>
#include <SushiBLAS/index/index_ops.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>

#include "channel_fold.hpp"
#include "task_options.hpp"

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            using SushiBLAS::operand_address;
            using SushiBLAS::OperandBinding;
            using SushiRuntime::BoundOperands;

            /** @brief Names the type the terms of elements of T are computed in. */
            template<typename T>
            using TermOf = SushiBLAS::Reduce::AccumulationOf<T>;

            /** @brief Returns `softplus(logit) - logit * target`, finite for every finite logit. */
            template<typename C>
            [[nodiscard]] C logistic_term(C logit, C target)
            {
                const C tail = sycl::log1p(sycl::exp(-sycl::fabs(logit)));
                return sycl::fmax(logit, C(0)) - logit * target + tail;
            }

            /** @brief Returns the derivative of logistic_term() by the logit. */
            template<typename C>
            [[nodiscard]] C logistic_slope(C logit, C target)
            {
                const C small = sycl::exp(-sycl::fabs(logit));
                const C share = logit >= C(0) ? C(1) / (C(1) + small) : small / (C(1) + small);
                return share - target;
            }

            /** @brief Folds the weighted terms of every logit into one sum. */
            struct LogisticFold
            {
                bool weighted = false;  /**< Whether weights is bound. */
                OperandBinding logits;  /**< The logits. */
                OperandBinding targets; /**< The targets. */
                OperandBinding weights; /**< The weights. */
                OperandBinding loss;    /**< Receives the sum. */

                /** @brief Returns what computes the term of a logit. */
                template<typename T, typename W>
                [[nodiscard]] auto open(const BoundOperands& operands) const
                {
                    const T* const x = operand_address<const T>(operands, logits);
                    const T* const t = operand_address<const T>(operands, targets);
                    const T* const w =
                        weighted ? operand_address<const T>(operands, weights) : nullptr;
                    return [=](std::size_t, std::size_t row)
                    {
                        using Sum = decltype(W{}.first.high);
                        using C = TermOf<T>;
                        const C factor = w != nullptr ? static_cast<C>(w[row]) : C(1);
                        const C term =
                            logistic_term(static_cast<C>(x[row]), static_cast<C>(t[row]));
                        return W{{static_cast<Sum>(term * factor), Sum(0)}, {}};
                    };
                }

                /** @brief Returns what writes the sum. */
                template<typename T, typename W>
                [[nodiscard]] auto store(const BoundOperands& operands) const
                {
                    T* const sum = operand_address<T>(operands, loss);
                    return [sum](std::size_t, const W& sums)
                    {
                        *sum = static_cast<T>(sums.first.high);
                    };
                }
            };

            /** @brief Writes the gradient by one logit. */
            struct WriteLogisticGradient
            {
                /** @brief Writes element @p i, each term of a weight of 1. */
                template<typename T>
                void operator()(std::size_t i, const T* dloss, const T* logits, const T* targets,
                                T* dlogits) const
                {
                    using C = TermOf<T>;
                    dlogits[i] = static_cast<T>(
                        static_cast<C>(*dloss)
                        * logistic_slope(static_cast<C>(logits[i]), static_cast<C>(targets[i])));
                }

                /** @brief Writes element @p i under its weight. */
                template<typename T>
                void operator()(std::size_t i, const T* dloss, const T* logits, const T* targets,
                                const T* weights, T* dlogits) const
                {
                    using C = TermOf<T>;
                    dlogits[i] = static_cast<T>(
                        static_cast<C>(*dloss) * static_cast<C>(weights[i])
                        * logistic_slope(static_cast<C>(logits[i]), static_cast<C>(targets[i])));
                }
            };
        } // namespace

        void record_logistic_loss(SushiBLAS::TaskRecorder& recorder,
                                  const SushiBLAS::Tensor& logits,
                                  const SushiBLAS::Tensor& targets,
                                  const SushiBLAS::Tensor* weights, SushiBLAS::Tensor& loss,
                                  const char* task_name, SushiRuntime::OperationID op_id)
        {
            SushiBLAS::OperandSet operands;
            operands.reads(logits).reads(targets).writes(loss);

            LogisticFold fold;
            fold.weighted = weights != nullptr;
            if (fold.weighted)
            {
                operands.reads(*weights);
                fold.weights = operands.bind(*weights);
            }
            fold.logits = operands.bind(logits);
            fold.targets = operands.bind(targets);
            fold.loss = operands.bind(loss);
            record_fold(recorder,
                        ChannelExtents{static_cast<std::size_t>(logits.num_elements), 1},
                        logits.dtype, operands, fold, task_name, op_id);
        }

        void record_logistic_loss_backward(SushiBLAS::TaskRecorder& recorder,
                                           const SushiBLAS::Tensor& dloss,
                                           const SushiBLAS::Tensor& logits,
                                           const SushiBLAS::Tensor& targets,
                                           const SushiBLAS::Tensor* weights,
                                           SushiBLAS::Tensor& dlogits, const char* task_name)
        {
            using SushiBLAS::Dispatch::bind_reads;
            using SushiBLAS::Dispatch::bind_writes;
            using SushiBLAS::Dispatch::read_as_element;
            using SushiBLAS::Dispatch::write_as_element;

            SushiBLAS::IndexOps index(recorder);
            const std::size_t elements = static_cast<std::size_t>(logits.num_elements);
            if (weights == nullptr)
            {
                index.for_each(elements,
                               bind_writes(bind_reads(WriteLogisticGradient{},
                                                      read_as_element(dloss),
                                                      read_as_element(logits),
                                                      read_as_element(targets)),
                                           write_as_element(dlogits)),
                               Detail::repeatable(task_name));
                return;
            }

            index.for_each(elements,
                           bind_writes(bind_reads(WriteLogisticGradient{}, read_as_element(dloss),
                                                  read_as_element(logits),
                                                  read_as_element(targets),
                                                  read_as_element(*weights)),
                                       write_as_element(dlogits)),
                           Detail::repeatable(task_name));
        }
    } // namespace DeviceKernels
} // namespace SushiAI
