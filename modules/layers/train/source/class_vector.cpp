/**************************************************************************/
/* class_vector.cpp                                                       */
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
 * @file class_vector.cpp
 * @brief Implements one value per class and the reader of class weights.
 * @author Mustafa Garip
 */

#include <SushiAI/train/class_vector.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/objective.hpp>

namespace SushiAI
{
    namespace Train
    {
        ClassVector::ClassVector(std::vector<double> values) noexcept : values_(std::move(values))
        {

        }

        Result<ClassVector> ClassVector::make(std::vector<double> values) noexcept
        {
            SA_FAIL_IF(values.empty(), StatusCode::InvalidDescription,
                       "A class vector holds one value per class; it was given none");
            for (std::size_t index = 0; index < values.size(); ++index)
            {
                SA_FAIL_IF(!std::isfinite(values[index]), StatusCode::InvalidDescription,
                           "The value of class {} is {}; a class value is finite", index,
                           values[index]);
            }

            return ClassVector(std::move(values));
        }

        void ClassVector::declare(const Graph::GraphBuilder& builder, ObjectiveLeaves& leaves,
                                  std::string_view role, DType dtype) const
        {
            if (!is_present())
                return;

            const Shape shape{static_cast<std::int64_t>(values_.size())};
            leaves.add(role, builder.input(shape, role, dtype));
        }

        Status ClassVector::feed(const ObjectiveLeaves& leaves, std::string_view role,
                                 Graph::TensorPool& pool) const
        {
            if (!is_present())
                return Status();

            SA_TRY_ASSIGN(SushiBLAS::Tensor* const leaf, find_leaf_tensor(leaves, role, pool));

            return write_reals(*leaf, SushiRuntime::span<const double>(values_.data(),
                                                                       values_.size()));
        }

        Result<std::vector<double>> read_class_values(const Config::Value& attributes,
                                                      std::string_view key, std::int64_t classes,
                                                      std::string_view context) noexcept
        {
            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                [&]() -> Result<std::vector<double>>
            {
                const std::string where = Config::member_of(context, key);
                SA_TRY_ASSIGN(const Config::Value& stated, attributes.at(key, context));
                SA_TRY_ASSIGN(const std::vector<Config::Value>& entries, stated.as_array(where));
                SA_FAIL_IF(entries.size() != static_cast<std::size_t>(classes),
                           StatusCode::InvalidDescription,
                           "{} holds {} values; the objective has {} classes", where,
                           entries.size(), classes);

                std::vector<double> values;
                values.reserve(entries.size());
                for (const Config::Value& entry : entries)
                {
                    SA_TRY_ASSIGN(const double value, Config::read_real(entry, where));
                    SA_FAIL_IF(!std::isfinite(value), StatusCode::InvalidDescription,
                               "{} holds {}; each value is finite", where, value);
                    values.push_back(value);
                }

                return values;
            });
        }

        Result<ClassVector> read_class_weights(const Config::Value& attributes,
                                               std::int64_t classes,
                                               std::string_view context) noexcept
        {
            if (!attributes.has(K_CLASS_WEIGHTS_KEY))
                return ClassVector();

            SA_TRY_ASSIGN(std::vector<double> weights,
                          read_class_values(attributes, K_CLASS_WEIGHTS_KEY, classes, context));
            for (const double weight : weights)
            {
                SA_FAIL_IF(weight < 0.0, StatusCode::InvalidDescription,
                           "{}: '{}' holds {}; a class weight is at least 0", context,
                           K_CLASS_WEIGHTS_KEY, weight);
            }

            return ClassVector::make(std::move(weights));
        }

    } // namespace Train
} // namespace SushiAI
