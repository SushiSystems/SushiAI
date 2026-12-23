/**************************************************************************/
/* validation_pass.hpp                                                    */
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
 * @file validation_pass.hpp
 * @brief Declares ValidationPass, the evaluation a training run makes of its validation data.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "The life of a run".
 */

#pragma once

#include <cstdint>
#include <memory>

#include <SushiAI/data/dataset.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/metrics.hpp>

#include "validation_form.hpp"

namespace SushiAI
{
    namespace Apps
    {
        /**
         * @class ValidationPass
         * @brief Measures the validation data at the epochs its interval names, with the
         *        averaged weights in place when the run states them.
         */
        class ValidationPass
        {
            public:
                ValidationPass(const ValidationPass&) = delete;
                ValidationPass& operator=(const ValidationPass&) = delete;
                ValidationPass(ValidationPass&&) = delete;
                ValidationPass& operator=(ValidationPass&&) = delete;
                virtual ~ValidationPass() = default;

                /** @brief Returns whether epoch @p epoch of the run, from 1, ends with a pass. */
                [[nodiscard]] bool is_due(std::int64_t epoch) const noexcept;

                /**
                 * @brief Measures every batch of the data, with the evaluation weights in.
                 * @pre The engine holds no recorded task.
                 * @return Each metric over the data, or the first failure of the weights, of a
                 *         read or of a step.
                 */
                [[nodiscard]] Result<Train::Metrics> run();

            protected:
                /** @brief Stores what run() puts in and how often a pass is due. */
                explicit ValidationPass(const ValidationContext& context) noexcept;

            private:
                /** @brief Measures every batch of the data over the weights in place. */
                [[nodiscard]] virtual Result<Train::Metrics> measure() = 0;

                /// @brief The backend the weights are written through; not owned.
                ExecutionBackend* backend_;

                /// @brief What puts the averaged weights in; null measures the trained ones.
                Optim::EvaluationWeights* weights_;

                /// @brief How many epochs pass between two passes.
                std::int64_t every_epochs_;
        };

        /**
         * @brief Builds the dataset of the file's "validation", shaped as the model reads it.
         * @return The dataset; InvalidDescription for another sample shape; or the failure of
         *         the data block.
         */
        [[nodiscard]] Result<std::unique_ptr<Data::Dataset>> make_validation_dataset(
            const ValidationContext& context);
    } // namespace Apps
} // namespace SushiAI
