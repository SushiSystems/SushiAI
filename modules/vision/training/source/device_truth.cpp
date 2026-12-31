/**************************************************************************/
/* device_truth.cpp                                                       */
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
 * @file device_truth.cpp
 * @brief Implements DeviceTruth.
 * @author Mustafa Garip
 */

#include "device_truth.hpp"

#include <algorithm>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/device_kernels/assignment_kernels.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/vision/detect/box_format.hpp>

namespace SushiAI::Vision::Training
{
    Status DeviceTruth::allocate(SushiBLAS::Engine& engine, std::size_t images, std::size_t slots)
    {
        const auto rows = static_cast<std::int64_t>(images * slots);
        SA_TRY_ASSIGN(boxes_, allocate_tensor(engine, Shape{rows, 4}));
        SA_TRY_ASSIGN(labels_, allocate_tensor(engine, Shape{rows}, DType::Int32));
        SA_TRY_ASSIGN(weights_, allocate_tensor(engine,
                                                Shape{static_cast<std::int64_t>(images)}));
        SA_TRY(write_elements(weights_, std::vector<float>(images, 1.0f)));

        images_ = images;
        slots_ = slots;
        weighted_ = false;
        return Status();
    }

    Status DeviceTruth::write(const Detect::GroundTruthBatch& truth)
    {
        const auto given = static_cast<std::size_t>(truth.max_boxes);
        SA_FATAL_IF(static_cast<std::size_t>(truth.batch) != images_ || given > slots_,
                    "a truth of {} images and {} boxes was written over {} images of {} slots",
                    truth.batch, truth.max_boxes, images_, slots_);

        staged_boxes_.assign(images_ * slots_ * Detect::K_BOX_VALUES, 0.0f);
        staged_labels_.assign(images_ * slots_, DeviceKernels::K_NO_BOX);
        for (std::size_t from = 0; from < images_ * given; ++from)
        {
            if (truth.valid[from] == 0)
                continue;

            const std::size_t into = from / given * slots_ + from % given;
            staged_labels_[into] = static_cast<std::int32_t>(truth.labels[from]);
            std::copy_n(truth.boxes.data() + from * Detect::K_BOX_VALUES, Detect::K_BOX_VALUES,
                        staged_boxes_.data() + into * Detect::K_BOX_VALUES);
        }
        SA_TRY(write_elements(boxes_, staged_boxes_));
        SA_TRY(write_elements(labels_, staged_labels_));

        if (truth.weights.empty() && !weighted_)
            return Status();

        weighted_ = !truth.weights.empty();
        return write_elements(weights_,
                              weighted_ ? truth.weights : std::vector<float>(images_, 1.0f));
    }

    std::size_t DeviceTruth::slots() const noexcept
    {
        return slots_;
    }

    const SushiBLAS::Tensor& DeviceTruth::boxes() const noexcept
    {
        return boxes_;
    }

    const SushiBLAS::Tensor& DeviceTruth::labels() const noexcept
    {
        return labels_;
    }

    const SushiBLAS::Tensor& DeviceTruth::weights() const noexcept
    {
        return weights_;
    }

} // namespace SushiAI::Vision::Training
