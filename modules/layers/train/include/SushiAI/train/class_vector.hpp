/**************************************************************************/
/* class_vector.hpp                                                       */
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
 * @file class_vector.hpp
 * @brief Declares one stated value per class that a loss applies through a leaf.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/tensor_pool.hpp>

namespace SushiAI
{
    namespace Train
    {
        class ObjectiveLeaves;

        /** @brief Names the key and the leaf of the weight of each class. */
        inline constexpr std::string_view K_CLASS_WEIGHTS_KEY = "class_weights";

        /** @brief Holds one value per class, or none, and writes them into a [C] leaf. */
        class ClassVector final
        {
            public:
                /** @brief Builds the absent vector: declare() and feed() do nothing. */
                ClassVector() noexcept = default;

                /**
                 * @brief Builds a vector of @p values, one per class.
                 * @return The vector, or InvalidDescription for no value or one not finite.
                 */
                [[nodiscard]] static Result<ClassVector> make(std::vector<double> values) noexcept;

                /** @brief Returns whether the vector holds values. */
                [[nodiscard]] bool is_present() const noexcept { return !values_.empty(); }

                /** @brief Returns the values, one per class; empty when absent. */
                [[nodiscard]] const std::vector<double>& values() const noexcept
                {
                    return values_;
                }

                /**
                 * @brief Declares the [C] leaf @p role; does nothing when absent.
                 * @param role Names the leaf and the graph input; it outlives the graph.
                 */
                void declare(const Graph::GraphBuilder& builder, ObjectiveLeaves& leaves,
                             std::string_view role, DType dtype) const;

                /**
                 * @brief Writes the values into the leaf @p role; does nothing when absent.
                 * @return Success, or the failure of the lookup or of the write.
                 */
                [[nodiscard]] Status feed(const ObjectiveLeaves& leaves, std::string_view role,
                                          Graph::TensorPool& pool) const;

            private:
                /** @brief Stores what make() has checked. */
                explicit ClassVector(std::vector<double> values) noexcept;

                /// @brief The value of each class.
                std::vector<double> values_;
        };

        /**
         * @brief Reads the optional K_CLASS_WEIGHTS_KEY of an objective section.
         * @param classes The count of values the list must hold.
         * @return The weights, absent without the key, or InvalidDescription for a list of
         *         another length or a weight that is negative or not a finite number.
         */
        [[nodiscard]] Result<ClassVector> read_class_weights(const Config::Value& attributes,
                                                             std::int64_t classes,
                                                             std::string_view context) noexcept;

        /**
         * @brief Reads @p key of @p attributes as a list of @p classes finite numbers.
         * @pre @p attributes has @p key.
         * @return The numbers, or InvalidDescription naming the key.
         */
        [[nodiscard]] Result<std::vector<double>> read_class_values(
            const Config::Value& attributes, std::string_view key, std::int64_t classes,
            std::string_view context) noexcept;

    } // namespace Train
} // namespace SushiAI
