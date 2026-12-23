/**************************************************************************/
/* truth_from_roles.cpp                                                   */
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
 * @file truth_from_roles.cpp
 * @brief Implements the roles a detection step reads and their copy into a ground truth.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#include <SushiAI/vision/training/truth_from_roles.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/data/roles.hpp>

namespace SushiAI::Vision::Training
{
    namespace
    {
        /** @brief Holds what the tensor of one role must be for the copy to read it. */
        struct RoleForm
        {
            std::string_view role; /**< Name the batch carries the tensor under. */
            int rank;              /**< Axes of the tensor, the batch axis counted. */
            DType dtype;           /**< Element type of the tensor. */
        };

        /** @brief Holds the form of the boxes role: [N, M, 4] float32. */
        constexpr RoleForm K_BOXES_FORM{Data::K_ROLE_BOXES, 3, DType::Float32};

        /** @brief Holds the form of the classes role: [N, M] int32. */
        constexpr RoleForm K_CLASSES_FORM{Data::K_ROLE_CLASSES, 2, DType::Int32};

        /** @brief Holds the form of the valid role: [N, M] float32. */
        constexpr RoleForm K_VALID_FORM{Data::K_ROLE_VALID, 2, DType::Float32};
        constexpr RoleForm K_WEIGHTS_FORM{Data::K_ROLE_SAMPLE_WEIGHT, 1, DType::Float32};

        /** @brief Returns the extents of @p role as "[2, 3, 4]". */
        std::string list_extents(const HostRole& role)
        {
            std::string text = "[";
            for (std::size_t axis = 0; axis < role.extents.size(); ++axis)
            {
                text += axis == 0 ? "" : ", ";
                text += std::to_string(role.extents[axis]);
            }
            return text + "]";
        }

        /** @brief Returns the names of @p roles in quotes, or "(none)". */
        std::string list_roles(const std::vector<HostRole>& roles)
        {
            std::string text;
            for (const HostRole& role : roles)
            {
                text += text.empty() ? "'" : ", '";
                text += role.role + "'";
            }
            return text.empty() ? std::string("(none)") : text;
        }

        /** @brief Returns the role of @p roles named @p name, or null. */
        const HostRole* find_host_role(const std::vector<HostRole>& roles, std::string_view name)
        {
            for (const HostRole& role : roles)
            {
                if (role.role == name)
                    return &role;
            }
            return nullptr;
        }

        /**
         * @brief Finds the role of @p roles named by @p form.
         * @return The role; InvalidDescription when @p roles lack it; Incompatible for another
         *         rank or element type, or values the host cannot read in order.
         */
        Result<const HostRole*> find_role(const std::vector<HostRole>& roles,
                                          const RoleForm& form)
        {
            const HostRole* const found = find_host_role(roles, form.role);
            SA_FAIL_IF(found == nullptr, StatusCode::InvalidDescription,
                       "The batch carries no role '{}', which a detection step reads; it "
                       "carries {}",
                       form.role, list_roles(roles));

            const HostRole& values = *found;
            SA_FAIL_IF(static_cast<int>(values.extents.size()) != form.rank
                           || values.dtype != form.dtype,
                       StatusCode::Incompatible,
                       "The role '{}' must hold {} of rank {}, but it holds {} {}", form.role,
                       dtype_name(form.dtype), form.rank, dtype_name(values.dtype),
                       list_extents(values));
            SA_FAIL_IF(values.values == nullptr, StatusCode::Incompatible,
                       "The role '{}' holds {} whose values the host cannot read in order",
                       form.role, list_extents(values));
            return &values;
        }

        /** @brief Checks that the [N, M] role @p values has the rows of @p boxes. */
        Status check_rows(const HostRole& values, std::string_view role, const HostRole& boxes)
        {
            SA_FAIL_IF(values.extents[0] != boxes.extents[0]
                           || values.extents[1] != boxes.extents[1],
                       StatusCode::Incompatible,
                       "The role '{}' holds {}, but the role '{}' holds {}; both must hold the "
                       "same images and object slots",
                       role, list_extents(values), Data::K_ROLE_BOXES, list_extents(boxes));
            return Status();
        }

        /** @brief Checks that each of the @p rows values of the valid role is 0 or 1. */
        /**
         * @brief Reads the `[B]` 'sample_weight' role into @p weights, or empties it when the
         *        batch carries none.
         */
        Status read_weights(const std::vector<HostRole>& roles, const HostRole& boxes,
                            std::vector<float>& weights)
        {
            if (find_host_role(roles, Data::K_ROLE_SAMPLE_WEIGHT) == nullptr)
            {
                weights.clear();
                return Status();
            }

            SA_TRY_ASSIGN(const HostRole* const stated, find_role(roles, K_WEIGHTS_FORM));
            SA_FAIL_IF(stated->extents[0] != boxes.extents[0], StatusCode::Incompatible,
                       "The role '{}' holds {}, but the role '{}' holds {}; both must hold the "
                       "same images",
                       Data::K_ROLE_SAMPLE_WEIGHT, list_extents(*stated), Data::K_ROLE_BOXES,
                       list_extents(boxes));

            const float* const first = static_cast<const float*>(stated->values);
            weights.assign(first, first + stated->extents[0]);
            return Status();
        }

        Status check_flags(const float* flags, std::size_t rows, std::size_t slots)
        {
            for (std::size_t row = 0; row < rows; ++row)
            {
                SA_FAIL_IF(flags[row] != 0.0f && flags[row] != 1.0f,
                           StatusCode::InvalidDescription,
                           "The role '{}' holds {} for slot {} of image {}; it holds 1 for a "
                           "slot in use and 0 for padding",
                           Data::K_ROLE_VALID, flags[row], row % slots, row / slots);
            }
            return Status();
        }
    } // namespace

    Result<std::vector<Data::TargetDescription>> describe_truth_roles(std::int64_t max_objects,
                                                                      std::int64_t classes) noexcept
    {
        SA_FAIL_IF(max_objects < 1, StatusCode::InvalidDescription,
                   "A detection step reads at least 1 object slot per image; got {}",
                   max_objects);
        SA_FAIL_IF(classes < 0, StatusCode::InvalidDescription,
                   "A detection step reads classes of a count of 0 or more; got {}", classes);

        return std::vector<Data::TargetDescription>{
            {std::string(K_BOXES_FORM.role), Shape{max_objects, K_TRUTH_BOX_VALUES},
             K_BOXES_FORM.dtype, 0},
            {std::string(K_CLASSES_FORM.role), Shape{max_objects}, K_CLASSES_FORM.dtype, classes},
            {std::string(K_VALID_FORM.role), Shape{max_objects}, K_VALID_FORM.dtype, 0}};
    }

    Status truth_from_host_roles(const std::vector<HostRole>& roles,
                                 Detect::GroundTruthBatch& truth) noexcept
    {
        SA_TRY_ASSIGN(const HostRole* const boxes, find_role(roles, K_BOXES_FORM));
        SA_TRY_ASSIGN(const HostRole* const classes, find_role(roles, K_CLASSES_FORM));
        SA_TRY_ASSIGN(const HostRole* const valid, find_role(roles, K_VALID_FORM));

        SA_FAIL_IF(boxes->extents[2] != K_TRUTH_BOX_VALUES, StatusCode::Incompatible,
                   "The role '{}' holds {}; its last axis must hold the {} values of a box",
                   Data::K_ROLE_BOXES, list_extents(*boxes), K_TRUTH_BOX_VALUES);
        SA_TRY(check_rows(*classes, Data::K_ROLE_CLASSES, *boxes));
        SA_TRY(check_rows(*valid, Data::K_ROLE_VALID, *boxes));

        const std::size_t slots = static_cast<std::size_t>(boxes->extents[1]);
        const std::size_t rows = static_cast<std::size_t>(boxes->extents[0]) * slots;
        const float* const flags = static_cast<const float*>(valid->values);
        SA_TRY(check_flags(flags, rows, slots));

        const float* const corners = static_cast<const float*>(boxes->values);
        const std::int32_t* const indices = static_cast<const std::int32_t*>(classes->values);

        // assign() keeps the storage of an array that already holds as many values.
        truth.batch = boxes->extents[0];
        truth.max_boxes = boxes->extents[1];
        truth.boxes.assign(corners, corners + rows * static_cast<std::size_t>(K_TRUTH_BOX_VALUES));
        truth.labels.assign(indices, indices + rows);
        SA_TRY(read_weights(roles, *boxes, truth.weights));
        truth.valid.resize(rows);
        for (std::size_t row = 0; row < rows; ++row)
            truth.valid[row] = static_cast<std::uint8_t>(flags[row] != 0.0f);

        return Status();
    }

    Status truth_from_roles(const Data::Batch& batch, Detect::GroundTruthBatch& truth) noexcept
    {
        std::vector<HostRole> roles;
        roles.reserve(batch.targets.size());
        for (const Data::BatchTarget& target : batch.targets)
        {
            const SushiBLAS::Tensor& tensor = target.values;
            HostRole role{target.role, {}, tensor.dtype, nullptr};
            for (int axis = 0; axis < tensor.rank; ++axis)
                role.extents.push_back(tensor.shape[static_cast<std::size_t>(axis)]);
            if (tensor.data_or_null() != nullptr && tensor.is_contiguous())
                role.values = tensor.data_or_null();
            roles.push_back(std::move(role));
        }
        return truth_from_host_roles(roles, truth);
    }

} // namespace SushiAI::Vision::Training
