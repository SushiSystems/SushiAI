/**************************************************************************/
/* top_rows_kernels.cpp                                                   */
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
 * @file top_rows_kernels.cpp
 * @brief Implements the choice of the largest values of each row, one work-group per row.
 * @author Mustafa Garip
 * @see modules/core/device_kernels/README.md
 */

#include <SushiAI/device_kernels/detection_decode_kernels.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiBLAS/cost/cost_shape.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            using SushiBLAS::operand_address;
            using SushiBLAS::OperandBinding;
            using SushiRuntime::BoundOperands;

            /** @brief Caps the work-items that share one row. */
            constexpr std::size_t K_ROW_ITEMS = 256;

            /** @brief Counts the bits of a rank. */
            constexpr int K_RANK_BITS = 32;

            /** @brief Returns an integer that orders as @p value does, a NaN above all. */
            [[nodiscard]] std::uint32_t rank_of(float value)
            {
                constexpr std::uint32_t K_SIGN = 0x80000000u;
                constexpr std::uint32_t K_INFINITY = 0x7F800000u;

                const auto bits = sycl::bit_cast<std::uint32_t>(value);
                const std::uint32_t magnitude = bits & ~K_SIGN;
                if (magnitude > K_INFINITY)
                    return ~0u;

                // Both zeros rank alike, so their order is the order of their positions.
                return (bits & K_SIGN) != 0 && magnitude != 0 ? ~bits : magnitude | K_SIGN;
            }

            /** @brief Shares a row among the one caller of the host body. */
            struct HostShare
            {
                /** @brief Returns the members that share a row. */
                [[nodiscard]] std::size_t members() const { return 1; }

                /** @brief Returns the place of this member. */
                [[nodiscard]] std::size_t member() const { return 0; }

                /** @brief Returns the sum of @p count over the members. */
                [[nodiscard]] std::uint32_t total(std::uint32_t count) const { return count; }

                /** @brief Returns the sum of @p count over the members ahead of this one. */
                [[nodiscard]] std::uint32_t ahead(std::uint32_t) const { return 0; }
            };

            /** @brief Shares a row among the items of a work-group. */
            struct GroupShare
            {
                const sycl::nd_item<1>& item; /**< The calling item. */

                /** @brief Returns the members that share a row. */
                [[nodiscard]] std::size_t members() const { return item.get_local_range(0); }

                /** @brief Returns the place of this member. */
                [[nodiscard]] std::size_t member() const { return item.get_local_id(0); }

                /** @brief Returns the sum of @p count over the members. */
                [[nodiscard]] std::uint32_t total(std::uint32_t count) const
                {
                    return sycl::reduce_over_group(item.get_group(), count, sycl::plus<>());
                }

                /** @brief Returns the sum of @p count over the members ahead of this one. */
                [[nodiscard]] std::uint32_t ahead(std::uint32_t count) const
                {
                    return sycl::exclusive_scan_over_group(item.get_group(), count,
                                                           sycl::plus<>());
                }
            };

            /** @brief Writes the positions of the largest values of one row. */
            struct ChooseRow
            {
                std::size_t columns;     /**< Values of a row. */
                std::uint32_t kept;      /**< Positions written per row. */
                const float* values;     /**< The matrix. */
                std::int64_t* positions; /**< Receives the positions. */

                /** @brief Counts the ranks of `[begin, end)` that are at least @p floor. */
                [[nodiscard]] static std::uint32_t count_from(const float* begin,
                                                              const float* end,
                                                              std::uint32_t floor)
                {
                    std::uint32_t count = 0;
                    for (const float* value = begin; value != end; ++value)
                        count += rank_of(*value) >= floor ? 1u : 0u;
                    return count;
                }

                /**
                 * @brief Writes the part of row @p row this member holds.
                 *
                 * The cut is the largest rank that at least `kept` values reach; the values above
                 * it are all taken, and of those equal to it the first ones fill the rest.
                 */
                template<typename Share>
                void operator()(std::size_t row, const Share& share) const
                {
                    const std::size_t part = (columns + share.members() - 1) / share.members();
                    const std::size_t first = std::min(columns, share.member() * part);
                    const std::size_t last = std::min(columns, first + part);
                    const float* const line = values + row * columns;

                    std::uint32_t cut = 0;
                    for (int bit = K_RANK_BITS - 1; bit >= 0; --bit)
                    {
                        const std::uint32_t raised = cut | (1u << bit);
                        if (share.total(count_from(line + first, line + last, raised)) >= kept)
                            cut = raised;
                    }

                    std::uint32_t above = 0;
                    std::uint32_t equal = 0;
                    for (std::size_t column = first; column < last; ++column)
                    {
                        const std::uint32_t rank = rank_of(line[column]);
                        above += rank > cut ? 1u : 0u;
                        equal += rank == cut ? 1u : 0u;
                    }

                    const std::uint32_t free_places = kept - share.total(above);
                    const std::uint32_t equal_ahead = share.ahead(equal);
                    const std::uint32_t equal_taken =
                        std::min(equal, free_places - std::min(free_places, equal_ahead));
                    std::uint32_t place = share.ahead(above + equal_taken);

                    std::int64_t* const chosen = positions + row * kept;
                    std::uint32_t equal_left = equal_taken;
                    for (std::size_t column = first; column < last; ++column)
                    {
                        const std::uint32_t rank = rank_of(line[column]);
                        if (rank < cut || (rank == cut && equal_left == 0))
                            continue;

                        equal_left -= rank == cut ? 1u : 0u;
                        chosen[place++] = static_cast<std::int64_t>(row * columns + column);
                    }
                }
            };
        } // namespace

        void record_top_rows(SushiBLAS::TaskRecorder& recorder, const SushiBLAS::Tensor& values,
                             SushiBLAS::Tensor& positions, const char* task_name,
                             SushiRuntime::OperationID op_id)
        {
            SushiBLAS::OperandSet operands;
            operands.reads(values).writes(positions);
            const OperandBinding from = operands.bind(values);
            const OperandBinding to = operands.bind(positions);

            SushiBLAS::TaskDescription description;
            description.name = task_name;
            description.operation = op_id;
            description.determinism = SushiRuntime::Determinism::Bitwise;
            description.shape = SushiBLAS::ReductionShape{values.num_elements,
                                                          positions.num_elements, values.dtype};
            description.submits_fixed_work = true;

            const auto rows = static_cast<std::size_t>(values.shape[0]);
            const auto columns = static_cast<std::size_t>(values.shape[1]);
            const auto kept = static_cast<std::uint32_t>(positions.shape[1]);
            recorder.record_pair(
                description, operands, "Top rows",
                [=](const SushiBLAS::KernelPairDispatcher& pair,
                    const std::vector<sycl::event>& deps, const BoundOperands& bound)
                {
                    const ChooseRow choose{columns, kept, operand_address<const float>(bound, from),
                                           operand_address<std::int64_t>(bound, to)};
                    return pair.run(
                        deps,
                        [&]
                        {
                            for (std::size_t row = 0; row < rows; ++row)
                                choose(row, HostShare{});
                        },
                        [&](sycl::queue& queue, const std::vector<sycl::event>& after)
                        {
                            const std::size_t items =
                                SushiBLAS::Launch::bounded_group_size(queue, K_ROW_ITEMS);
                            return queue.submit([&](sycl::handler& h)
                            {
                                h.depends_on(after);
                                SushiBLAS::Launch::per_group(
                                    h, rows, items,
                                    [choose](std::size_t row, const sycl::nd_item<1>& item)
                                    {
                                        choose(row, GroupShare{item});
                                    });
                            });
                        });
                });
        }
    } // namespace DeviceKernels
} // namespace SushiAI
