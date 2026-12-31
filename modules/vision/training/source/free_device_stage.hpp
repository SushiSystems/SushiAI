/**************************************************************************/
/* free_device_stage.hpp                                                  */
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
 * @file free_device_stage.hpp
 * @brief Declares FreeDeviceStage, the kernels that assign one copy of an anchor-free head.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/device_kernels/assignment_kernels.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/training/free_assignment_stage.hpp>
#include <SushiAI/vision/training/free_objective.hpp>

#include "device_truth.hpp"

namespace SushiAI::Vision::Training
{
    /** @brief Finds the tensor of a port by the name the objective gives it. */
    using NamedPorts = std::unordered_map<std::string, const SushiBLAS::Tensor*>;

    /** @brief Finds the tensor of a leaf by the role the objective gives it. */
    using NamedLeaves = std::unordered_map<std::string, SushiBLAS::Tensor*>;

    /**
     * @brief Records what FreeAssignmentStage computes for one copy of the head as kernels over
     *        the tensors of its ports and leaves.
     * @see docs/design/VISION/README.md
     */
    class FreeDeviceStage final
    {
        public:
            /**
             * @brief Allocates what the kernels keep and writes the leaves no truth changes.
             * @param ports Holds the ports of @p branch.
             * @param leaves Holds each leaf of @p branch that @p objective reads.
             * @pre The engine and the tensors outlive the stage.
             * @return The stage; InvalidDescription for a port whose values an INT32 cannot
             *         count; or the failure of an allocation or a copy.
             */
            [[nodiscard]] static Result<std::unique_ptr<FreeDeviceStage>> make(
                SushiBLAS::Engine& engine, const FreeObjective& objective, FreeBranch branch,
                const NamedPorts& ports, const NamedLeaves& leaves);

            FreeDeviceStage(const FreeDeviceStage&) = delete;
            FreeDeviceStage& operator=(const FreeDeviceStage&) = delete;
            FreeDeviceStage(FreeDeviceStage&&) = delete;
            FreeDeviceStage& operator=(FreeDeviceStage&&) = delete;
            ~FreeDeviceStage() = default;

            /** @brief Allocates what depends on the box slots of an image. */
            [[nodiscard]] Status resize(SushiBLAS::Engine& engine, std::size_t slots);

            /**
             * @brief Records the assignment of @p truth and the writes of its leaves.
             * @pre resize() took the slots of @p truth, which outlives the recording.
             */
            void record(SushiBLAS::TaskRecorder& recorder, const DeviceTruth& truth);

            /**
             * @brief Checks what the last run of the kernels found in the ports.
             * @return InvalidDescription naming the first value of a level that is not finite,
             *         or the failure of a copy.
             */
            [[nodiscard]] Status check_ports();

        private:
            /** @brief Holds the tensors of one level and its place among the anchors. */
            struct Level
            {
                DeviceKernels::AssignmentLevel place; /**< Its anchors. */
                const SushiBLAS::Tensor* boxes;       /**< Its box port. */
                const SushiBLAS::Tensor* scores;      /**< Its score port. */
                std::size_t first_list = 0;           /**< Its first list of a box. */
                SushiBLAS::Tensor first_bad;          /**< `[2]` first value not finite. */

                /** @brief Holds the leaves the loss reads, by kind. */
                std::map<FreeLeafKind, SushiBLAS::Tensor*> leaves;
            };

            /** @brief Takes the settings of @p branch. */
            FreeDeviceStage(const FreeObjective& objective, FreeBranch branch);

            /** @brief Finds the ports and the leaves of every level. */
            void find_tensors(const FreeObjective& objective, FreeBranch branch,
                              const NamedPorts& ports, const NamedLeaves& leaves);

            /** @brief Allocates what does not depend on the truth and writes the anchors. */
            [[nodiscard]] Status prepare(SushiBLAS::Engine& engine,
                                         const FreeObjective& objective);

            /** @brief Writes the leaves every batch reads the same. */
            [[nodiscard]] Status write_constant_leaves(const std::vector<float>& points);

            /** @brief Records one ranking of the candidates, its picks and its contests. */
            void record_ranking(SushiBLAS::TaskRecorder& recorder, std::size_t kept, bool settled,
                                const DeviceKernels::AssignmentState& state);

            /** @brief Records the writes of the leaves of @p level the loss reads. */
            void record_leaves(SushiBLAS::TaskRecorder& recorder, Level& level,
                               const DeviceTruth& truth,
                               const DeviceKernels::AssignmentState& state);

            /** @brief Returns the leaf of @p kind of @p level, or null when the loss reads none. */
            [[nodiscard]] static SushiBLAS::Tensor* leaf_of(const Level& level, FreeLeafKind kind);

            /// @brief Holds the extents of the head; its box slots are set by resize().
            DeviceKernels::AssignmentExtents extents_{};

            /// @brief Holds how a box and a prediction are measured.
            DeviceKernels::AssignmentRule rule_{};

            /// @brief Holds the candidates a box keeps in the first and in the second ranking.
            std::array<std::size_t, 2> kept_{};

            /// @brief Holds the lists of one box over all levels.
            std::size_t lists_ = 0;

            /// @brief Holds the width and the height of the network input in pixels.
            std::array<float, 2> image_size_{};

            /// @brief Holds every level, finest first.
            std::vector<Level> levels_;

            /// @brief Points at the `[1]` leaf the class loss divides by.
            SushiBLAS::Tensor* divisor_ = nullptr;

            /// @brief Holds `[A, 3]` anchor centres in grid units and strides.
            SushiBLAS::Tensor anchors_;

            /// @brief Holds `[B * A, 4]` predicted corners in pixels.
            SushiBLAS::Tensor predicted_;

            /// @brief Holds `[B * A]` INT32 owners.
            SushiBLAS::Tensor owners_;

            /// @brief Holds `[B * A]` INT32 counts of the boxes that picked an anchor.
            SushiBLAS::Tensor holders_;

            /// @brief Holds `[B * M, S, K]` metrics of the lists.
            SushiBLAS::Tensor list_metrics_;

            /// @brief Holds `[B * M, S, K]` INT32 anchors of the lists.
            SushiBLAS::Tensor list_anchors_;

            /// @brief Holds `[B * M, K]` metrics of the picks.
            SushiBLAS::Tensor pick_metrics_;

            /// @brief Holds `[B * M, K]` INT32 anchors of the picks.
            SushiBLAS::Tensor pick_anchors_;

            /// @brief Holds `[B * A]` metrics of the owned anchors.
            SushiBLAS::Tensor metrics_;

            /// @brief Holds `[B * M, 2]` INT32 bits of the maxima of a box.
            SushiBLAS::Tensor largest_;

            /// @brief Holds `[B * A]` soft class targets.
            SushiBLAS::Tensor scores_;

            /// @brief Holds the `[1]` sum of the soft class targets.
            SushiBLAS::Tensor total_;
    };

} // namespace SushiAI::Vision::Training
