/**************************************************************************/
/* host_target_assignment.cpp                                             */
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
 * @file host_target_assignment.cpp
 * @brief Implements HostTargetAssignment.
 * @author Mustafa Garip
 */

#include "host_target_assignment.hpp"

#include <cstddef>

#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/profile/profile.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI::Vision::Training
{
    HostTargetAssignment::HostTargetAssignment(HostAssignment& host) noexcept : host_(&host)
    {

    }

    const std::vector<HostValue>& HostTargetAssignment::ports() const noexcept
    {
        return host_->ports();
    }

    const std::vector<HostValue>& HostTargetAssignment::leaves() const noexcept
    {
        return host_->leaves();
    }

    Status HostTargetAssignment::check(const Detect::GroundTruthBatch& truth) const noexcept
    {
        return host_->check(truth);
    }

    Status HostTargetAssignment::bind(ExecutionBackend&,
                                      SushiRuntime::span<const SushiBLAS::Tensor* const> ports,
                                      SushiRuntime::span<SushiBLAS::Tensor* const> leaves) noexcept
    {
        SA_FAIL_IF(ports.size() != host_->ports().size() || leaves.size() != host_->leaves().size(),
                   StatusCode::InvalidDescription,
                   "the host assignment describes {} ports and {} leaves; got {} and {} tensors",
                   host_->ports().size(), host_->leaves().size(), ports.size(), leaves.size());

        return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                        [this, ports, leaves]() -> Status
        {
            ports_.assign(ports.begin(), ports.end());
            leaves_.assign(leaves.begin(), leaves.end());
            port_values_.resize(ports_.size());
            port_views_.resize(ports_.size());
            return Status();
        });
    }

    Status HostTargetAssignment::assign(const Detect::GroundTruthBatch& truth) noexcept
    {
        return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Execute,
                                        [this, &truth]() -> Status
        {
            SA_TRY(read_ports());
            SA_TRY(host_->assign(SushiRuntime::span<const SushiRuntime::span<const float>>(
                                     port_views_.data(), port_views_.size()),
                                 truth));
            return write_leaves();
        });
    }

    Status HostTargetAssignment::read_ports()
    {
        SA_ZONE("host", "readback");
        for (std::size_t port = 0; port < ports_.size(); ++port)
        {
            std::vector<float>& held = port_values_[port];
            held.resize(static_cast<std::size_t>(ports_[port]->num_elements));
            SA_TRY(read_elements(*ports_[port], 0,
                                 SushiRuntime::span<float>(held.data(), held.size())));
            port_views_[port] = SushiRuntime::span<const float>(held.data(), held.size());
        }

        return Status();
    }

    Status HostTargetAssignment::write_leaves()
    {
        // The assignment opens its own "host.assign" zone, so this one only holds the writes.
        SA_ZONE("host", "assign");
        for (std::size_t leaf = 0; leaf < leaves_.size(); ++leaf)
        {
            staged_.resize(static_cast<std::size_t>(leaves_[leaf]->num_elements));
            SA_TRY(host_->write_leaf(leaf,
                                     SushiRuntime::span<float>(staged_.data(), staged_.size())));
            SA_TRY(write_elements(*leaves_[leaf], 0, SushiRuntime::span<const float>(
                                                         staged_.data(), staged_.size())));
        }

        return Status();
    }

} // namespace SushiAI::Vision::Training
