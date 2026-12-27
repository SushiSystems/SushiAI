/**************************************************************************/
/* role_match.cpp                                                         */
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
 * @file role_match.cpp
 * @brief Implements the check of the roles a step reads against the roles a dataset publishes.
 * @author Mustafa Garip
 */

#include <SushiAI/train/role_match.hpp>

#include <string>
#include <vector>
#include <SushiLog/text/text_format.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/train/objective.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /**
             * @brief Renders @p target as "4 classes of int32 [] per sample", or as "a vocabulary
             *        of 32 ids in int32 [8] per sample" when it holds indices into one.
             */
            std::string describe(const Data::TargetDescription& target)
            {
                const std::string values = SushiLog::format_text(
                    "{} {} per sample", dtype_name(target.dtype), target.sample_shape.to_string());

                if (target.classes == 0)
                    return values;

                return target.is_counted
                     ? SushiLog::format_text("{} classes of {}", target.classes, values)
                     : SushiLog::format_text("a vocabulary of {} ids in {}", target.classes,
                                             values);
            }

            /** @brief Lists the roles of @p targets in quotes, or "(none)". */
            std::string list_roles(const std::vector<Data::TargetDescription>& targets)
            {
                std::string listed;
                for (const Data::TargetDescription& target : targets)
                {
                    if (!listed.empty())
                        listed += ", ";
                    listed += "'" + target.role + "'";
                }

                return listed.empty() ? std::string("(none)") : listed;
            }

            /** @brief Returns whether the index values of @p published fit those @p required reads. */
            bool fits_classes(const Data::TargetDescription& required,
                              const Data::TargetDescription& published) noexcept
            {
                if (required.classes == 0)
                    return true;

                // A table gathered by an id serves every vocabulary it has a row for.
                return required.is_counted ? published.classes == required.classes
                                           : published.classes <= required.classes;
            }

            /** @brief Returns whether @p published serves a step that reads @p required. */
            bool is_served_by(const Data::TargetDescription& required,
                              const Data::TargetDescription& published) noexcept
            {
                return required.sample_shape == published.sample_shape
                    && required.dtype == published.dtype
                    && fits_classes(required, published);
            }

            /** @brief Checks one role of a step against @p dataset. */
            [[nodiscard]] Status match_role(const Data::TargetDescription& required,
                                            const Data::Dataset& dataset)
            {
                const Data::TargetDescription* published =
                    Data::find_target(dataset.targets(), required.role);

                SA_FAIL_IF(published == nullptr, StatusCode::InvalidDescription,
                           "The dataset '{}' does not publish the role '{}', which the step "
                           "reads as {}; it publishes {}",
                           dataset.name(), required.role, describe(required),
                           list_roles(dataset.targets()));
                SA_FAIL_IF(!is_served_by(required, *published), StatusCode::Incompatible,
                           "The dataset '{}' publishes the role '{}' as {}, but the step was "
                           "compiled for {}",
                           dataset.name(), required.role, describe(*published),
                           describe(required));

                return Status();
            }
        } // namespace

        Status match_roles(const ObjectiveLeaves& leaves, const Data::Dataset& dataset) noexcept
        {
            SA_TRY(match_roles(leaves.required(), dataset));

            for (const std::string_view role : {Data::K_ROLE_SOFT_LABELS,
                                                Data::K_ROLE_SAMPLE_WEIGHT})
            {
                SA_FAIL_IF(Data::find_target(dataset.targets(), role) != nullptr &&
                               !leaves.accepts(role),
                           StatusCode::InvalidDescription,
                           "The dataset '{}' publishes '{}', which changes the loss, and the "
                           "objective does not read it",
                           dataset.name(), role);
            }

            return Status();
        }

        Status match_roles(const std::vector<Data::TargetDescription>& required,
                           const Data::Dataset& dataset) noexcept
        {
            return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                            [&required, &dataset]() -> Status
            {
                for (const Data::TargetDescription& role : required)
                    SA_TRY(match_role(role, dataset));

                return Status();
            });
        }

    } // namespace Train
} // namespace SushiAI
