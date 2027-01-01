/**************************************************************************/
/* detection_decode_kernels.cpp                                           */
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
 * @file detection_decode_kernels.cpp
 * @brief Implements the decode of anchor-free levels and of anchor slots, one index per cell.
 * @author Mustafa Garip
 * @see modules/core/device_kernels/README.md
 */

#include <SushiAI/device_kernels/detection_decode_kernels.hpp>

#include <cstddef>

#include <SushiBLAS/arithmetic/device_math.hpp>
#include <SushiBLAS/functor_map/read_binding.hpp>
#include <SushiBLAS/functor_map/write_binding.hpp>
#include <SushiBLAS/index/index_ops.hpp>

#include "free_box_terms.hpp"
#include "task_options.hpp"

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            using Detail::K_BOX_SIDES;
            using Detail::repeatable;
            using SushiBLAS::Dispatch::bind_reads;
            using SushiBLAS::Dispatch::bind_writes;
            using SushiBLAS::Dispatch::read_as;
            using SushiBLAS::Dispatch::write_as;

            /** @brief Places the centre of a cell from its corner, in cells. */
            constexpr float K_CELL_CENTRE = 0.5f;

            /** @brief Counts the entries of an anchor slot ahead of its classes. */
            constexpr std::size_t K_FIRST_CLASS = 5;

            /** @brief Names the entry of a slot that holds its objectness. */
            constexpr std::size_t K_OBJECTNESS = 4;

            /** @brief Holds the grid of a `[B, H, W, channels]` head. */
            struct HeadGrid
            {
                std::size_t height;   /**< Rows of the grid. */
                std::size_t width;    /**< Columns of the grid. */
                std::size_t channels; /**< Values of a cell. */

                /** @brief Returns the column of cell @p i of the batch. */
                [[nodiscard]] float column(std::size_t i) const
                {
                    return static_cast<float>(i % width);
                }

                /** @brief Returns the row, within its image, of cell @p i of the batch. */
                [[nodiscard]] float row(std::size_t i) const
                {
                    return static_cast<float>((i / width) % height);
                }
            };

            /** @brief Returns the grid of the NHWC tensor @p head. */
            [[nodiscard]] HeadGrid grid_of(const SushiBLAS::Tensor& head)
            {
                return HeadGrid{static_cast<std::size_t>(head.shape[1]),
                                static_cast<std::size_t>(head.shape[2]),
                                static_cast<std::size_t>(head.shape[3])};
            }

            /** @brief Returns the cells of every image of the NHWC tensor @p head. */
            [[nodiscard]] std::size_t cells_of(const SushiBLAS::Tensor& head)
            {
                return static_cast<std::size_t>(head.num_elements / head.shape[3]);
            }

            /** @brief Returns the logistic of @p logit. */
            [[nodiscard]] float logistic(float logit)
            {
                return 1.0f / (1.0f + SushiBLAS::Math::exp(-logit));
            }

            /** @brief Decodes the distances of one cell into a box. */
            struct DecodeSides
            {
                HeadGrid grid;    /**< The grid of the level. */
                std::size_t bins; /**< Bins of a side. */
                float stride;     /**< Pixels of a cell. */

                /** @brief Returns the distance the bins at @p logits stand for, in cells. */
                [[nodiscard]] float distance(const float* logits) const
                {
                    return bins == 1 ? logits[0]
                                     : Detail::distribution_of<float>(logits, bins).expected;
                }

                /** @brief Writes the box of cell @p i. */
                void operator()(std::size_t i, const float* sides, float* boxes) const
                {
                    const float* const logits = sides + i * grid.channels;
                    const float point[2] = {grid.column(i) + K_CELL_CENTRE,
                                            grid.row(i) + K_CELL_CENTRE};
                    float* const box = boxes + i * K_BOX_SIDES;
                    for (std::size_t axis = 0; axis < 2; ++axis)
                    {
                        const float first = point[axis] - distance(logits + axis * bins);
                        const float last = point[axis] + distance(logits + (axis + 2) * bins);
                        box[axis] = (first + last) * 0.5f * stride;
                        box[axis + 2] = (last - first) * stride;
                    }
                }
            };

            /** @brief Reads logits whose sides are exponents. */
            struct LogisticRule
            {
                /** @brief Returns the activated offset of an entry. */
                static float offset(float value) { return logistic(value); }

                /** @brief Returns the factor an entry scales its anchor by. */
                static float side(float value) { return SushiBLAS::Math::exp(value); }

                /** @brief Returns the probability of an objectness or class entry. */
                static float score(float value) { return logistic(value); }
            };

            /** @brief Reads logits whose sides are twice their logistic, squared. */
            struct SquaredLogisticRule
            {
                /** @brief Returns the activated offset of an entry. */
                static float offset(float value) { return logistic(value); }

                /** @brief Returns the factor an entry scales its anchor by. */
                static float side(float value)
                {
                    const float doubled = 2.0f * logistic(value);
                    return doubled * doubled;
                }

                /** @brief Returns the probability of an objectness or class entry. */
                static float score(float value) { return logistic(value); }
            };

            /** @brief Reads entries that arrive in (0, 1). */
            struct ActivatedRule
            {
                /** @brief Returns the offset of an entry as it is. */
                static float offset(float value) { return value; }

                /** @brief Returns the factor an entry scales its anchor by. */
                static float side(float value) { return value * value * 4.0f; }

                /** @brief Returns the probability of an entry as it is. */
                static float score(float value) { return value; }
            };

            /** @brief Reads plain offsets, sides that are exponents and scores that are logits. */
            struct OffsetRule
            {
                /** @brief Returns the offset of an entry as it is. */
                static float offset(float value) { return value; }

                /** @brief Returns the factor an entry scales its anchor by. */
                static float side(float value) { return SushiBLAS::Math::exp(value); }

                /** @brief Returns the probability of an objectness or class entry. */
                static float score(float value) { return logistic(value); }
            };

            /**
             * @brief Decodes one anchor slot of one cell.
             * @tparam Rule Gives `offset(value)`, `side(value)` and `score(value)`.
             */
            template<typename Rule>
            struct DecodeSlot
            {
                HeadGrid grid;       /**< The grid of the head. */
                std::size_t first;   /**< The first entry of the slot within a cell. */
                std::size_t classes; /**< Classes of the slot. */
                float scale;         /**< Stretch of an offset. */
                float shift;         /**< Taken off a stretched offset. */
                float stride[2];     /**< Pixels of a cell along x and y. */
                float anchor[2];     /**< Width and height of the anchor in pixels. */

                /** @brief Writes the box, the scores and the best score of cell @p i. */
                void operator()(std::size_t i, const float* head, float* boxes, float* scores,
                                float* best) const
                {
                    const float* const slot = head + i * grid.channels + first;
                    const float cell[2] = {grid.column(i), grid.row(i)};
                    float* const box = boxes + i * K_BOX_SIDES;
                    for (std::size_t axis = 0; axis < 2; ++axis)
                    {
                        const float offset = Rule::offset(slot[axis]) * scale - shift;
                        box[axis] = (cell[axis] + offset) * stride[axis];
                        box[axis + 2] = Rule::side(slot[axis + 2]) * anchor[axis];
                    }

                    const float objectness = Rule::score(slot[K_OBJECTNESS]);
                    float* const row = scores + i * classes;
                    float largest = 0.0f;
                    for (std::size_t label = 0; label < classes; ++label)
                    {
                        row[label] = objectness * Rule::score(slot[K_FIRST_CLASS + label]);
                        if (row[label] > largest || !SushiBLAS::Math::isfinite(row[label]))
                            largest = row[label];
                    }
                    best[i] = largest;
                }
            };

            /** @brief Records the decode of one slot under @p Rule. */
            template<typename Rule>
            void record_slot(SushiBLAS::TaskRecorder& recorder, const SushiBLAS::Tensor& head,
                             const AnchorSlotGeometry& geometry, SushiBLAS::Tensor& boxes,
                             SushiBLAS::Tensor& scores, SushiBLAS::Tensor& best,
                             const char* task_name)
            {
                const auto classes = static_cast<std::size_t>(scores.shape[1]);
                const DecodeSlot<Rule> decode{
                    grid_of(head),
                    static_cast<std::size_t>(geometry.slot) * (K_FIRST_CLASS + classes),
                    classes,
                    geometry.scale_xy,
                    (geometry.scale_xy - 1.0f) / 2.0f,
                    {geometry.stride_x, geometry.stride_y},
                    {geometry.anchor_width, geometry.anchor_height}};

                SushiBLAS::IndexOps index(recorder);
                index.for_each(cells_of(head),
                               bind_writes(bind_reads(decode, read_as<float>(head)),
                                           write_as<float>(boxes), write_as<float>(scores),
                                           write_as<float>(best)),
                               repeatable(task_name));
            }
        } // namespace

        void record_free_box_decode(SushiBLAS::TaskRecorder& recorder,
                                    const SushiBLAS::Tensor& sides, float stride,
                                    SushiBLAS::Tensor& boxes, const char* task_name)
        {
            const HeadGrid grid = grid_of(sides);
            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                cells_of(sides),
                bind_writes(bind_reads(DecodeSides{grid, grid.channels / K_BOX_SIDES, stride},
                                       read_as<float>(sides)),
                            write_as<float>(boxes)),
                repeatable(task_name));
        }

        void record_anchor_decode(SushiBLAS::TaskRecorder& recorder,
                                  const SushiBLAS::Tensor& head,
                                  const AnchorSlotGeometry& geometry, SushiBLAS::Tensor& boxes,
                                  SushiBLAS::Tensor& scores, SushiBLAS::Tensor& best,
                                  const char* task_name)
        {
            switch (geometry.coding)
            {
                case SlotCoding::Logistic:
                    return record_slot<LogisticRule>(recorder, head, geometry, boxes, scores,
                                                     best, task_name);
                case SlotCoding::SquaredLogistic:
                    return record_slot<SquaredLogisticRule>(recorder, head, geometry, boxes,
                                                            scores, best, task_name);
                case SlotCoding::Activated:
                    return record_slot<ActivatedRule>(recorder, head, geometry, boxes, scores,
                                                      best, task_name);
                case SlotCoding::Offset:
                    return record_slot<OffsetRule>(recorder, head, geometry, boxes, scores, best,
                                                   task_name);
            }
        }
    } // namespace DeviceKernels
} // namespace SushiAI
