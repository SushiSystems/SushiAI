/**************************************************************************/
/* host_target_assignment.hpp                                             */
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
 * @file host_target_assignment.hpp
 * @brief Declares HostTargetAssignment, which runs a HostAssignment over tensors.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>

#include <SushiAI/vision/training/target_assignment.hpp>

namespace SushiAI::Vision::Training
{
    /** @brief Copies the ports to the host, assigns there and copies the leaves back. */
    class HostTargetAssignment final : public TargetAssignment
    {
        public:
            /** @brief Runs @p host, which must outlive the assignment. */
            explicit HostTargetAssignment(HostAssignment& host) noexcept;

            HostTargetAssignment(const HostTargetAssignment&) = delete;
            HostTargetAssignment& operator=(const HostTargetAssignment&) = delete;
            HostTargetAssignment(HostTargetAssignment&&) = delete;
            HostTargetAssignment& operator=(HostTargetAssignment&&) = delete;
            ~HostTargetAssignment() override = default;

            [[nodiscard]] const std::vector<HostValue>& ports() const noexcept override;
            [[nodiscard]] const std::vector<HostValue>& leaves() const noexcept override;
            [[nodiscard]] Status check(
                const Detect::GroundTruthBatch& truth) const noexcept override;
            [[nodiscard]] Status bind(
                ExecutionBackend& backend,
                SushiRuntime::span<const SushiBLAS::Tensor* const> ports,
                SushiRuntime::span<SushiBLAS::Tensor* const> leaves) noexcept override;
            [[nodiscard]] Status assign(const Detect::GroundTruthBatch& truth) noexcept override;

        private:
            /** @brief Copies every port to the host. */
            [[nodiscard]] Status read_ports();

            /** @brief Copies every leaf of the last assignment to its tensor. */
            [[nodiscard]] Status write_leaves();

            /// @brief Names the ports and the leaves and assigns the truth; not owned.
            HostAssignment* host_;

            /// @brief Points at the tensor of each port.
            std::vector<const SushiBLAS::Tensor*> ports_;

            /// @brief Points at the tensor of each leaf.
            std::vector<SushiBLAS::Tensor*> leaves_;

            /// @brief Holds the values of each port, copied to the host.
            std::vector<std::vector<float>> port_values_;

            /// @brief Views port_values_ as the host assignment reads them.
            std::vector<SushiRuntime::span<const float>> port_views_;

            /// @brief Holds the values of the leaf write_leaves() copies next.
            std::vector<float> staged_;
    };

} // namespace SushiAI::Vision::Training
