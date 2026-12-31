/**************************************************************************/
/* free_box_loss_kernels.cpp                                              */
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
 * @file free_box_loss_kernels.cpp
 * @brief Implements the box and distribution terms of an anchor-free loss and their gradient.
 * @author Mustafa Garip
 * @see modules/core/device_kernels/README.md
 */

#include <SushiAI/device_kernels/detection_loss_kernels.hpp>

#include <cstddef>

#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/functor_map/read_binding.hpp>
#include <SushiBLAS/functor_map/write_binding.hpp>
#include <SushiBLAS/index/index_ops.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>

#include "channel_fold.hpp"
#include "free_box_terms.hpp"
#include "task_options.hpp"

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            using Detail::Dual;
            using Detail::K_BOX_SIDES;
            using Detail::SideDistribution;
            using SushiBLAS::operand_address;
            using SushiBLAS::OperandBinding;
            using SushiRuntime::BoundOperands;

            /** @brief Names the values of a row of anchor points: x, then y. */
            constexpr std::size_t K_POINT_VALUES = 2;

            /** @brief Names the type the terms of elements of T are computed in. */
            template<typename T>
            using TermOf = SushiBLAS::Reduce::AccumulationOf<T>;

            /** @brief Points at the arrays of one level, element type T. */
            template<typename T>
            struct LevelArrays
            {
                const T* boxes;       /**< The port. */
                const T* mask;        /**< 0 where no box is assigned. */
                const T* weight;      /**< The weight of a box. */
                const T* targets;     /**< The assigned boxes. */
                const T* points;      /**< The anchor points. */
                const T* bin_weights; /**< The bin weights, or null. */
            };

            /** @brief Holds what one anchor predicts, read from its row of the port. */
            template<typename C>
            struct Prediction
            {
                SideDistribution<C> sides[K_BOX_SIDES]; /**< Set for more than one bin. */
                C corners[K_BOX_SIDES];                 /**< x1 y1 x2 y2 in grid units. */
                C target[K_BOX_SIDES];                  /**< The assigned box. */
            };

            /** @brief Reads the prediction of anchor @p row and the box assigned to it. */
            template<typename C, typename T>
            [[nodiscard]] Prediction<C> read_prediction(const LevelArrays<T>& level,
                                                        std::size_t bins, std::size_t row)
            {
                Prediction<C> made{};
                const T* const logits = level.boxes + row * K_BOX_SIDES * bins;
                for (std::size_t side = 0; side < K_BOX_SIDES; ++side)
                {
                    if (bins > 1)
                        made.sides[side] =
                            Detail::distribution_of<C>(logits + side * bins, bins);
                    const C distance =
                        bins > 1 ? made.sides[side].expected : static_cast<C>(logits[side]);
                    const C point =
                        static_cast<C>(level.points[row * K_POINT_VALUES + side % K_POINT_VALUES]);
                    made.corners[side] =
                        side < K_POINT_VALUES ? point - distance : point + distance;
                    made.target[side] = static_cast<C>(level.targets[row * K_BOX_SIDES + side]);
                }
                return made;
            }

            /** @brief Folds the anchors of one level into the box and the distribution sum. */
            struct BoxTermFold
            {
                std::size_t bins = 1;        /**< Bins of a side. */
                OperandBinding boxes;        /**< The port. */
                OperandBinding mask;         /**< The box mask. */
                OperandBinding weight;       /**< The weight of a box. */
                OperandBinding targets;      /**< The assigned boxes. */
                OperandBinding points;       /**< The anchor points. */
                OperandBinding bin_weights;  /**< The bin weights; bound for more than one bin. */
                OperandBinding box;          /**< Receives the box sum. */
                OperandBinding distribution; /**< Receives the other; bound as bin_weights is. */

                /** @brief Returns what computes both terms of an anchor. */
                template<typename T, typename W>
                [[nodiscard]] auto open(const BoundOperands& operands) const
                {
                    const bool distributed = bins > 1;
                    const LevelArrays<T> level{
                        operand_address<const T>(operands, boxes),
                        operand_address<const T>(operands, mask),
                        operand_address<const T>(operands, weight),
                        operand_address<const T>(operands, targets),
                        operand_address<const T>(operands, points),
                        distributed ? operand_address<const T>(operands, bin_weights) : nullptr};

                    return [level, bins = bins](std::size_t, std::size_t row)
                    {
                        using Sum = decltype(W{}.first.high);
                        using C = TermOf<T>;
                        if (level.mask[row * K_BOX_SIDES] == T(0))
                            return W{};

                        const Prediction<C> found = read_prediction<C>(level, bins, row);
                        const C miss = C(1) - Detail::complete_iou(found.corners, found.target);
                        const C box_term = miss * static_cast<C>(level.weight[row]);

                        C entropy = C(0);
                        const std::size_t values = bins > 1 ? K_BOX_SIDES * bins : 0;
                        const std::size_t first = row * K_BOX_SIDES * bins;
                        for (std::size_t value = 0; value < values; ++value)
                            entropy -= static_cast<C>(level.bin_weights[first + value])
                                     * found.sides[value / bins].log_probability(
                                           static_cast<C>(level.boxes[first + value]));

                        return W{{static_cast<Sum>(box_term), Sum(0)},
                                 {static_cast<Sum>(entropy), Sum(0)}};
                    };
                }

                /** @brief Returns what writes both sums. */
                template<typename T, typename W>
                [[nodiscard]] auto store(const BoundOperands& operands) const
                {
                    T* const box_sum = operand_address<T>(operands, box);
                    T* const distribution_sum =
                        bins > 1 ? operand_address<T>(operands, distribution) : nullptr;
                    return [=](std::size_t, const W& sums)
                    {
                        *box_sum = static_cast<T>(sums.first.high);
                        if (distribution_sum != nullptr)
                            *distribution_sum = static_cast<T>(sums.second.high);
                    };
                }
            };

            /**
             * @brief Writes the gradient of both sums by the row of the port of anchor @p row.
             * @param dbox The gradient of the box sum.
             * @param ddistribution The gradient of the distribution sum; read for bin weights.
             */
            template<typename C, typename T>
            void write_gradient(const LevelArrays<T>& level, std::size_t bins, std::size_t row,
                                C dbox, C ddistribution, T* dboxes)
            {
                const std::size_t first = row * K_BOX_SIDES * bins;
                if (level.mask[row * K_BOX_SIDES] == T(0))
                {
                    for (std::size_t value = 0; value < K_BOX_SIDES * bins; ++value)
                        dboxes[first + value] = T(0);
                    return;
                }

                const Prediction<C> found = read_prediction<C>(level, bins, row);
                Dual<C> corners[K_BOX_SIDES];
                for (std::size_t side = 0; side < K_BOX_SIDES; ++side)
                    corners[side] = Dual<C>::variable(found.corners[side], side);
                const Dual<C> overlap = Detail::complete_iou(corners, found.target);
                const C factor = -dbox * static_cast<C>(level.weight[row]);

                for (std::size_t side = 0; side < K_BOX_SIDES; ++side)
                {
                    // The low corners move against the distances to them.
                    const C towards = side < K_POINT_VALUES ? C(-1) : C(1);
                    const C ddistance = factor * towards * overlap.slope[side];
                    const std::size_t at = first + side * bins;
                    if (bins == 1)
                    {
                        dboxes[at] = static_cast<T>(ddistance);
                        continue;
                    }

                    const SideDistribution<C>& bin_shares = found.sides[side];
                    C held = C(0);
                    for (std::size_t bin = 0; bin < bins; ++bin)
                        held += static_cast<C>(level.bin_weights[at + bin]);

                    for (std::size_t bin = 0; bin < bins; ++bin)
                    {
                        const C share = sycl::exp(
                            bin_shares.log_probability(static_cast<C>(level.boxes[at + bin])));
                        const C by_distance =
                            ddistance * share * (static_cast<C>(bin) - bin_shares.expected);
                        const C by_entropy =
                            share * held - static_cast<C>(level.bin_weights[at + bin]);
                        dboxes[at + bin] =
                            static_cast<T>(by_distance + ddistribution * by_entropy);
                    }
                }
            }

            /** @brief Writes the gradient of the box sum alone, for one bin a side. */
            struct WriteDistanceGradient
            {
                /** @brief Writes the row of anchor @p row. */
                template<typename T>
                void operator()(std::size_t row, const T* boxes, const T* mask, const T* weight,
                                const T* targets, const T* points, const T* dbox,
                                T* dboxes) const
                {
                    using C = TermOf<T>;
                    write_gradient<C>(
                        LevelArrays<T>{boxes, mask, weight, targets, points, nullptr}, 1, row,
                        static_cast<C>(*dbox), C(0), dboxes);
                }
            };

            /** @brief Writes the gradient of both sums, for several bins a side. */
            struct WriteBinGradient
            {
                std::size_t bins; /**< Bins of a side, above 1. */

                /** @brief Writes the row of anchor @p row. */
                template<typename T>
                void operator()(std::size_t row, const T* boxes, const T* mask, const T* weight,
                                const T* targets, const T* points, const T* bin_weights,
                                const T* dbox, const T* ddistribution, T* dboxes) const
                {
                    using C = TermOf<T>;
                    write_gradient<C>(
                        LevelArrays<T>{boxes, mask, weight, targets, points, bin_weights}, bins,
                        row, static_cast<C>(*dbox), static_cast<C>(*ddistribution), dboxes);
                }
            };

            /** @brief Returns the anchors of the level @p operands names. */
            [[nodiscard]] std::size_t anchors_of(const FreeBoxOperands& operands) noexcept
            {
                return static_cast<std::size_t>(operands.weight.num_elements);
            }

            /** @brief Returns the bins of a side of the level @p operands names. */
            [[nodiscard]] std::size_t bins_of(const FreeBoxOperands& operands) noexcept
            {
                return static_cast<std::size_t>(operands.boxes.num_elements)
                     / (anchors_of(operands) * K_BOX_SIDES);
            }
        } // namespace

        void record_free_box_loss(SushiBLAS::TaskRecorder& recorder,
                                  const FreeBoxOperands& operands, SushiBLAS::Tensor& box,
                                  SushiBLAS::Tensor* distribution, const char* task_name,
                                  SushiRuntime::OperationID op_id)
        {
            SushiBLAS::OperandSet declared;
            declared.reads(operands.boxes)
                .reads(operands.mask)
                .reads(operands.weight)
                .reads(operands.targets)
                .reads(operands.points)
                .writes(box);

            BoxTermFold fold;
            fold.bins = bins_of(operands);
            if (fold.bins > 1)
            {
                declared.reads(*operands.bin_weights).writes(*distribution);
                fold.bin_weights = declared.bind(*operands.bin_weights);
                fold.distribution = declared.bind(*distribution);
            }
            fold.boxes = declared.bind(operands.boxes);
            fold.mask = declared.bind(operands.mask);
            fold.weight = declared.bind(operands.weight);
            fold.targets = declared.bind(operands.targets);
            fold.points = declared.bind(operands.points);
            fold.box = declared.bind(box);
            record_fold(recorder, ChannelExtents{anchors_of(operands), 1}, operands.boxes.dtype,
                        declared, fold, task_name, op_id);
        }

        void record_free_box_loss_backward(SushiBLAS::TaskRecorder& recorder,
                                           const FreeBoxOperands& operands,
                                           const SushiBLAS::Tensor& dbox,
                                           const SushiBLAS::Tensor* ddistribution,
                                           SushiBLAS::Tensor& dboxes, const char* task_name)
        {
            using SushiBLAS::Dispatch::bind_reads;
            using SushiBLAS::Dispatch::bind_writes;
            using SushiBLAS::Dispatch::read_as_element;
            using SushiBLAS::Dispatch::write_as_element;

            SushiBLAS::IndexOps index(recorder);
            const std::size_t bins = bins_of(operands);
            if (bins == 1)
            {
                index.for_each(
                    anchors_of(operands),
                    bind_writes(
                        bind_reads(WriteDistanceGradient{}, read_as_element(operands.boxes),
                                   read_as_element(operands.mask),
                                   read_as_element(operands.weight),
                                   read_as_element(operands.targets),
                                   read_as_element(operands.points), read_as_element(dbox)),
                        write_as_element(dboxes)),
                    Detail::repeatable(task_name));
                return;
            }

            index.for_each(
                anchors_of(operands),
                bind_writes(
                    bind_reads(WriteBinGradient{bins}, read_as_element(operands.boxes),
                               read_as_element(operands.mask), read_as_element(operands.weight),
                               read_as_element(operands.targets),
                               read_as_element(operands.points),
                               read_as_element(*operands.bin_weights), read_as_element(dbox),
                               read_as_element(*ddistribution)),
                    write_as_element(dboxes)),
                Detail::repeatable(task_name));
        }
    } // namespace DeviceKernels
} // namespace SushiAI
