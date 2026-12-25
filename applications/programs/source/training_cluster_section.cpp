/**************************************************************************/
/* training_cluster_section.cpp                                           */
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
 * @file training_cluster_section.cpp
 * @brief Implements read_training_cluster.
 * @author Mustafa Garip
 */

#include "training_cluster_section.hpp"

#include <cstddef>
#include <string_view>
#include <SushiRuntime/placement/placement_rule.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /**
             * @brief Returns the "if_absent" of @p action and when it runs a replica on the
             *        master's device, as a refusal says it; empty for "fail", which never does.
             */
            [[nodiscard]] std::string_view master_fallback(
                SushiRuntime::AbsentAction action) noexcept
            {
                switch (action)
                {
                    case SushiRuntime::AbsentAction::Local:
                        return "'local', which runs a lost worker's replica on the master's device";
                    case SushiRuntime::AbsentAction::Wait:
                        return "'wait', which runs a lost worker's replica on the master's device "
                               "once its 'wait_ms' has passed";
                    case SushiRuntime::AbsentAction::Fail:
                        break;
                }
                return {};
            }
        } // namespace

        Result<Distribution::ClusterSection> read_training_cluster(const Config::TrainSpec& spec)
        {
            SA_TRY_ASSIGN(Distribution::ClusterSection section,
                          Distribution::ClusterSection::read(spec.cluster, spec.base));
            if (!spec.deterministic)
                return section;

            const std::size_t count = section.plan().replica_count();
            for (std::size_t replica = 0; replica < count; ++replica)
            {
                const std::string_view fallback =
                    master_fallback(section.absent_policy_of(replica).action);
                SA_FAIL_IF(!fallback.empty(), StatusCode::InvalidDescription,
                           "'cluster' replica {} states 'if_absent': {}, and 'deterministic' is "
                           "true; state 'deterministic': false in a file of version 3 or later, or "
                           "use 'fail'",
                           replica, fallback);
            }
            return section;
        }

    } // namespace Apps
} // namespace SushiAI
