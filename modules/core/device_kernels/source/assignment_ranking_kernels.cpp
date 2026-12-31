/**************************************************************************/
/* assignment_ranking_kernels.cpp                                         */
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
 * @file assignment_ranking_kernels.cpp
 * @brief Implements the kernels that rank the anchors of each box and leave each anchor one owner.
 * @author Mustafa Garip
 * @see modules/core/device_kernels/README.md
 */

#include <SushiAI/device_kernels/assignment_kernels.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/device_math.hpp>
#include <SushiBLAS/functor_map/read_binding.hpp>
#include <SushiBLAS/functor_map/update_binding.hpp>
#include <SushiBLAS/functor_map/write_binding.hpp>
#include <SushiBLAS/index/index_ops.hpp>

#include "assignment_rows.hpp"
#include "task_options.hpp"

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            using Detail::K_BOX_VALUES;
            using Detail::LevelRows;
            using Detail::repeatable;
            using Detail::PairMeasure;
            using Detail::SharedWord;
            using SushiBLAS::Dispatch::bind_reads;
            using SushiBLAS::Dispatch::bind_updates;
            using SushiBLAS::Dispatch::bind_writes;
            using SushiBLAS::Dispatch::read_as;
            using SushiBLAS::Dispatch::update_as;
            using SushiBLAS::Dispatch::write_as;

            /** @brief Marks the end of a list that holds fewer anchors than it has places. */
            constexpr float K_LIST_END = -1.0f;

            /**
             * @brief Keeps the largest metrics of one list, largest first; of equal ones, the
             *        entry that came first stays ahead.
             */
            struct RankedList
            {
                float* metrics;        /**< `[kept]` places for the metrics. */
                std::int32_t* anchors; /**< `[kept]` places for the anchors. */
                std::size_t kept;      /**< The places of the list. */
                std::size_t count = 0; /**< The places taken. */

                /** @brief Enters an anchor; returns false when it ranks below a full list. */
                bool enter(float metric, std::int32_t anchor)
                {
                    if (count == kept && !(metric > metrics[kept - 1]))
                        return false;

                    std::size_t at = count < kept ? count++ : kept - 1;
                    for (; at > 0 && metric > metrics[at - 1]; --at)
                    {
                        metrics[at] = metrics[at - 1];
                        anchors[at] = anchors[at - 1];
                    }
                    metrics[at] = metric;
                    anchors[at] = anchor;
                    return true;
                }

                /** @brief Marks the end of a list with free places. */
                void close()
                {
                    if (count < kept)
                        metrics[count] = K_LIST_END;
                }
            };

            /** @brief Decodes the box of one port row and frees its anchor. */
            struct DecodePrediction
            {
                LevelRows rows;      /**< Places the port among all anchors. */
                std::size_t bins;    /**< Bins of a box side. */
                std::size_t classes; /**< Classes of a score row. */

                /** @brief Returns the mean bin under the softmax of @p logits. */
                float distance(const float* logits) const
                {
                    if (bins == 1)
                        return logits[0];

                    float peak = logits[0];
                    for (std::size_t bin = 1; bin < bins; ++bin)
                        peak = std::max(peak, logits[bin]);

                    float total = 0.0f;
                    float weighted = 0.0f;
                    for (std::size_t bin = 0; bin < bins; ++bin)
                    {
                        const float weight = SushiBLAS::Math::exp(logits[bin] - peak);
                        total += weight;
                        weighted += weight * static_cast<float>(bin);
                    }
                    return weighted / total;
                }

                /** @brief Lowers @p first to the index of the first bad value of row @p i. */
                static void note_bad(const float* port, std::size_t i, std::size_t width,
                                     std::int32_t& first)
                {
                    for (std::size_t at = i * width; at < (i + 1) * width; ++at)
                    {
                        if (SushiBLAS::Math::isfinite(port[at]))
                            continue;

                        SharedWord(first).fetch_min(static_cast<std::int32_t>(at));
                        return;
                    }
                }

                /** @brief Writes the corners in pixels and clears the row of the anchor. */
                void operator()(std::size_t i, const float* anchors, const float* boxes,
                                const float* scores, std::int32_t* first_bad, float* predicted,
                                std::int32_t* owners, std::int32_t* holders) const
                {
                    const std::size_t width = K_BOX_VALUES * bins;
                    note_bad(boxes, i, width, first_bad[0]);
                    note_bad(scores, i, classes, first_bad[1]);

                    const std::size_t row = rows.row(i);
                    const float* const anchor = anchors + rows.anchor(i) * K_ANCHOR_VALUES;
                    const float* const logits = boxes + i * width;
                    float* const corners = predicted + row * K_BOX_VALUES;
                    for (std::size_t axis = 0; axis < 2; ++axis)
                    {
                        const float before = distance(logits + axis * bins);
                        const float after = distance(logits + (axis + 2) * bins);
                        corners[axis] = (anchor[axis] - before) * anchor[2];
                        corners[axis + 2] = (anchor[axis] + after) * anchor[2];
                    }
                    owners[row] = K_NO_BOX;
                    holders[row] = 0;
                }
            };

            /** @brief Ranks one slice of a level's anchors for one box. */
            struct RankSlice
            {
                AssignmentExtents extents; /**< The extents of the assignment. */
                LevelRows rows;            /**< Places the level among all anchors. */
                AssignmentRule rule;       /**< Measures an anchor for the box. */
                CandidateLists cut;        /**< The places of the lists. */
                std::size_t first_list;    /**< The level's first list of a box. */
                std::size_t slices;        /**< The lists of the level. */
                bool settled;              /**< Ranks owned anchors, not those of the region. */

                /** @brief Writes list i % slices of the level for box slot i / slices. */
                void operator()(std::size_t i, const float* anchors, const float* boxes,
                                const std::int32_t* labels, const float* predicted,
                                const std::int32_t* owners, const float* scores,
                                float* list_metrics, std::int32_t* list_anchors) const
                {
                    const std::size_t slot = i / slices;
                    if (labels[slot] == K_NO_BOX)
                        return;

                    const std::size_t part = i % slices;
                    const std::size_t image = slot / extents.boxes;
                    const std::size_t label = static_cast<std::size_t>(labels[slot]);
                    const std::size_t place =
                        (slot * cut.lists + first_list + part) * cut.kept;
                    RankedList list{list_metrics + place, list_anchors + place, cut.kept};

                    const std::size_t end = std::min((part + 1) * cut.slice, rows.cells);
                    for (std::size_t cell = part * cut.slice; cell < end; ++cell)
                    {
                        const std::size_t at = image * rows.cells + cell;
                        const std::size_t row = rows.row(at);
                        const std::int32_t anchor = static_cast<std::int32_t>(rows.anchor(at));

                        bool held = false;
                        float metric = 0.0f;
                        if (!settled || owners[row] == static_cast<std::int32_t>(slot))
                        {
                            const PairMeasure pair = Detail::measure_pair(
                                rule, boxes + slot * K_BOX_VALUES,
                                anchors + rows.anchor(at) * K_ANCHOR_VALUES,
                                predicted + row * K_BOX_VALUES,
                                scores[at * extents.classes + label]);
                            held = settled || pair.inside;
                            metric = pair.metric;
                        }
                        // An anchor the box does not hold takes a place too, and is then lost.
                        list.enter(metric, held ? anchor : ~anchor);
                    }
                    list.close();
                }
            };

            /** @brief Merges the lists of one box and enters its picks. */
            struct MergeLists
            {
                AssignmentExtents extents; /**< The extents of the assignment. */
                CandidateLists cut;        /**< The places of the lists. */

                /** @brief Counts each held pick in its anchor's row and names the box there. */
                void operator()(std::size_t slot, const std::int32_t* labels,
                                const float* list_metrics, const std::int32_t* list_anchors,
                                std::int32_t* owners, std::int32_t* holders, float* pick_metrics,
                                std::int32_t* pick_anchors, std::int32_t* largest) const
                {
                    for (std::size_t value = 0; value < K_LARGEST_VALUES; ++value)
                        largest[slot * K_LARGEST_VALUES + value] = 0;
                    if (labels[slot] == K_NO_BOX)
                        return;

                    RankedList picks{pick_metrics + slot * cut.kept,
                                     pick_anchors + slot * cut.kept, cut.kept};
                    const std::size_t first = slot * cut.lists * cut.kept;
                    for (std::size_t list = 0; list < cut.lists; ++list)
                    {
                        const std::size_t begin = first + list * cut.kept;
                        for (std::size_t at = begin; at < begin + cut.kept; ++at)
                        {
                            // A list is sorted, so what follows a refused entry is refused too.
                            if (list_metrics[at] == K_LIST_END
                                || !picks.enter(list_metrics[at], list_anchors[at]))
                                break;
                        }
                    }

                    const std::size_t image = slot / extents.boxes;
                    for (std::size_t pick = 0; pick < picks.count; ++pick)
                    {
                        if (picks.anchors[pick] < 0)
                            continue;

                        const std::size_t row = image * extents.anchors
                                              + static_cast<std::size_t>(picks.anchors[pick]);
                        SharedWord(holders[row]).fetch_add(1);
                        SharedWord(owners[row]).store(static_cast<std::int32_t>(slot));
                    }
                }
            };

            /** @brief Leaves the anchor of one row one owner or none. */
            struct SettleRow
            {
                AssignmentExtents extents; /**< The extents of the assignment. */
                float smallest_side;       /**< The least side of a box's region. */

                /** @brief Names the owner of row @p row and clears its holders. */
                void operator()(std::size_t row, const float* anchors, const float* boxes,
                                const std::int32_t* labels, const float* predicted,
                                std::int32_t* owners, std::int32_t* holders) const
                {
                    const std::int32_t picked = holders[row];
                    holders[row] = 0;
                    if (picked == 1)
                        return;

                    owners[row] = K_NO_BOX;
                    if (picked == 0)
                        return;

                    const float* const anchor =
                        anchors + (row % extents.anchors) * K_ANCHOR_VALUES;
                    const std::size_t first = row / extents.anchors * extents.boxes;
                    float largest = K_LIST_END;
                    for (std::size_t slot = first; slot < first + extents.boxes; ++slot)
                    {
                        if (labels[slot] == K_NO_BOX)
                            continue;

                        const float* const box = boxes + slot * K_BOX_VALUES;
                        const float overlap =
                            Detail::region_holds(box, smallest_side, anchor)
                                ? Detail::complete_overlap(box, predicted + row * K_BOX_VALUES)
                                : 0.0f;
                        if (overlap > largest)
                        {
                            largest = overlap;
                            owners[row] = static_cast<std::int32_t>(slot);
                        }
                    }
                }
            };

            /** @brief Measures the anchor of one port row for its owner. */
            struct MeasureOwner
            {
                LevelRows rows;      /**< Places the port among all anchors. */
                std::size_t classes; /**< Classes of a score row. */
                AssignmentRule rule; /**< Measures an anchor for the box. */

                /** @brief Writes the metric and raises the maxima of the owner. */
                void operator()(std::size_t i, const float* anchors, const float* boxes,
                                const std::int32_t* labels, const float* predicted,
                                const std::int32_t* owners, const float* scores,
                                std::int32_t* largest, float* metrics) const
                {
                    const std::size_t row = rows.row(i);
                    metrics[row] = 0.0f;
                    if (owners[row] == K_NO_BOX)
                        return;

                    const std::size_t slot = static_cast<std::size_t>(owners[row]);
                    const PairMeasure pair = Detail::measure_pair(
                        rule, boxes + slot * K_BOX_VALUES,
                        anchors + rows.anchor(i) * K_ANCHOR_VALUES,
                        predicted + row * K_BOX_VALUES,
                        scores[i * classes + static_cast<std::size_t>(labels[slot])]);
                    metrics[row] = pair.metric;

                    // The bits of floats that are not negative order as the floats do.
                    std::int32_t* const held = largest + slot * K_LARGEST_VALUES;
                    SharedWord(held[0]).fetch_max(sycl::bit_cast<std::int32_t>(pair.metric));
                    SharedWord(held[1]).fetch_max(sycl::bit_cast<std::int32_t>(pair.overlap));
                }
            };

            /** @brief Scales the metric of one anchor to the largest overlap of its owner. */
            struct ScoreRow
            {
                float epsilon; /**< The term added to the divisor. */

                /** @brief Writes the soft class target of row @p row. */
                void operator()(std::size_t row, const std::int32_t* owners,
                                const float* metrics, const std::int32_t* largest,
                                float* scores) const
                {
                    scores[row] = 0.0f;
                    if (owners[row] == K_NO_BOX)
                        return;

                    const std::int32_t* const held =
                        largest + static_cast<std::size_t>(owners[row]) * K_LARGEST_VALUES;
                    scores[row] = metrics[row] * sycl::bit_cast<float>(held[1])
                                / (sycl::bit_cast<float>(held[0]) + epsilon);
                }
            };

            /** @brief Writes the larger of a total and a floor. */
            struct FloorTotal
            {
                float least; /**< The floor. */

                /** @brief Writes element @p i. */
                void operator()(std::size_t i, const float* total, float* divisor) const
                {
                    divisor[i] = std::max(total[i], least);
                }
            };
        } // namespace

        void record_prediction_decode(SushiBLAS::TaskRecorder& recorder,
                                      const AssignmentExtents& extents,
                                      const AssignmentLevel& level,
                                      const SushiBLAS::Tensor& box_port,
                                      const SushiBLAS::Tensor& score_port,
                                      const AssignmentState& state, SushiBLAS::Tensor& first_bad)
        {
            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                extents.images * level.anchors,
                bind_writes(
                    bind_updates(
                        bind_reads(DecodePrediction{Detail::rows_of(extents, level), extents.bins,
                                                    extents.classes},
                                   read_as<float>(state.anchors), read_as<float>(box_port),
                                   read_as<float>(score_port)),
                        update_as<std::int32_t>(first_bad)),
                    write_as<float>(state.predicted), write_as<std::int32_t>(state.owners),
                    write_as<std::int32_t>(state.holders)),
                repeatable("sushiai.assignment.decode"));
        }

        void record_candidate_lists(SushiBLAS::TaskRecorder& recorder,
                                    const AssignmentExtents& extents,
                                    const AssignmentLevel& level, const AssignmentRule& rule,
                                    const CandidateLists& cut, std::size_t first_list,
                                    bool settled, const SushiBLAS::Tensor& score_port,
                                    const AssignmentState& state)
        {
            const std::size_t slices = (level.anchors + cut.slice - 1) / cut.slice;
            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                extents.images * extents.boxes * slices,
                bind_writes(
                    bind_reads(RankSlice{extents, Detail::rows_of(extents, level), rule, cut,
                                         first_list, slices, settled},
                               read_as<float>(state.anchors), read_as<float>(state.boxes),
                               read_as<std::int32_t>(state.labels),
                               read_as<float>(state.predicted),
                               read_as<std::int32_t>(state.owners), read_as<float>(score_port)),
                    write_as<float>(state.list_metrics),
                    write_as<std::int32_t>(state.list_anchors)),
                repeatable("sushiai.assignment.rank"));
        }

        void record_candidate_picks(SushiBLAS::TaskRecorder& recorder,
                                    const AssignmentExtents& extents, const CandidateLists& cut,
                                    const AssignmentState& state)
        {
            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                extents.images * extents.boxes,
                bind_writes(
                    bind_updates(bind_reads(MergeLists{extents, cut},
                                            read_as<std::int32_t>(state.labels),
                                            read_as<float>(state.list_metrics),
                                            read_as<std::int32_t>(state.list_anchors)),
                                 update_as<std::int32_t>(state.owners),
                                 update_as<std::int32_t>(state.holders)),
                    write_as<float>(state.pick_metrics),
                    write_as<std::int32_t>(state.pick_anchors),
                    write_as<std::int32_t>(state.largest)),
                repeatable("sushiai.assignment.pick"));
        }

        void record_contest_settling(SushiBLAS::TaskRecorder& recorder,
                                     const AssignmentExtents& extents, const AssignmentRule& rule,
                                     const AssignmentState& state)
        {
            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                extents.images * extents.anchors,
                bind_updates(bind_reads(SettleRow{extents, rule.smallest_side},
                                        read_as<float>(state.anchors),
                                        read_as<float>(state.boxes),
                                        read_as<std::int32_t>(state.labels),
                                        read_as<float>(state.predicted)),
                             update_as<std::int32_t>(state.owners),
                             update_as<std::int32_t>(state.holders)),
                repeatable("sushiai.assignment.settle"));
        }

        void record_owner_metrics(SushiBLAS::TaskRecorder& recorder,
                                  const AssignmentExtents& extents, const AssignmentLevel& level,
                                  const AssignmentRule& rule, const SushiBLAS::Tensor& score_port,
                                  const AssignmentState& state)
        {
            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                extents.images * level.anchors,
                bind_writes(
                    bind_updates(
                        bind_reads(MeasureOwner{Detail::rows_of(extents, level), extents.classes,
                                                rule},
                                   read_as<float>(state.anchors), read_as<float>(state.boxes),
                                   read_as<std::int32_t>(state.labels),
                                   read_as<float>(state.predicted),
                                   read_as<std::int32_t>(state.owners),
                                   read_as<float>(score_port)),
                        update_as<std::int32_t>(state.largest)),
                    write_as<float>(state.metrics)),
                repeatable("sushiai.assignment.measure"));
        }

        void record_target_scores(SushiBLAS::TaskRecorder& recorder,
                                  const AssignmentExtents& extents, const AssignmentRule& rule,
                                  const AssignmentState& state)
        {
            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                extents.images * extents.anchors,
                bind_writes(bind_reads(ScoreRow{rule.epsilon},
                                       read_as<std::int32_t>(state.owners),
                                       read_as<float>(state.metrics),
                                       read_as<std::int32_t>(state.largest)),
                            write_as<float>(state.scores)),
                repeatable("sushiai.assignment.score"));
        }

        void record_score_divisor(SushiBLAS::TaskRecorder& recorder,
                                  const SushiBLAS::Tensor& total, float least,
                                  SushiBLAS::Tensor& divisor)
        {
            SushiBLAS::IndexOps index(recorder);
            index.for_each(1,
                           bind_writes(bind_reads(FloorTotal{least}, read_as<float>(total)),
                                       write_as<float>(divisor)),
                           repeatable("sushiai.assignment.divisor"));
        }
    } // namespace DeviceKernels
} // namespace SushiAI
