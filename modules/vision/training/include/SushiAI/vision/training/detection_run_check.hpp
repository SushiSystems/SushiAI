/**************************************************************************/
/* detection_run_check.hpp                                                */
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
 * @file detection_run_check.hpp
 * @brief Declares the check of a dataset and a run plan that every detection run makes.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

#include <SushiAI/data/dataset.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI::Vision::Training
{
    /** @brief States what the model being trained fixes about a run. */
    struct DetectionRunSubject
    {
        std::string_view run_name;     /**< Opens a message, such as "An anchor run". */
        std::string_view batch_origin; /**< Says what fixed the batch: "heads were declared for". */
        std::int64_t batch = 0;        /**< Images per step the model was built for. */
        std::int64_t classes = 0;      /**< Classes the model holds. */
        bool reads_sample_weight = false; /**< Whether the loss reads 'sample_weight'. */
    };

    /** @brief States how a run walks the dataset. */
    struct DetectionRunPlan
    {
        std::int64_t epochs = 1;       /**< Passes over the dataset; at least 1. */
        std::int64_t first_epoch = 0;  /**< Epoch index the first pass reads, from 0. */
        std::size_t first_batch = 0;   /**< Batch the first pass starts at. */
    };

    /**
     * @brief Checks that @p dataset can feed the model of @p subject for the run @p plan states.
     * @param dataset Publishes the boxes, classes and valid roles of a detection step.
     * @param subject The batch and the classes the model fixes.
     * @param plan The epochs and the start of the run.
     * @return Success; InvalidDescription or Incompatible for a plan or a dataset no run can
     *         use; or the failure of the role match.
     */
    [[nodiscard]] Status check_detection_run(const Data::Dataset& dataset,
                                             const DetectionRunSubject& subject,
                                             const DetectionRunPlan& plan) noexcept;

} // namespace SushiAI::Vision::Training
