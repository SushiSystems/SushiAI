/**************************************************************************/
/* device_truth.hpp                                                       */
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
 * @file device_truth.hpp
 * @brief Declares DeviceTruth, the ground truth of a batch in the memory the kernels read.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/detect/ground_truth.hpp>

namespace SushiAI::Vision::Training
{
    /** @brief Holds the boxes, the labels and the image weights of a batch in tensors. */
    class DeviceTruth final
    {
        public:
            /**
             * @brief Allocates tensors for @p images images of @p slots boxes each, and gives
             *        every image the weight 1.
             */
            [[nodiscard]] Status allocate(SushiBLAS::Engine& engine, std::size_t images,
                                          std::size_t slots);

            /**
             * @brief Copies @p truth into the tensors; a slot it leaves empty gets K_NO_BOX.
             * @pre @p truth holds the images allocate() took and at most slots() boxes each.
             */
            [[nodiscard]] Status write(const Detect::GroundTruthBatch& truth);

            /** @brief Returns the box slots of an image; 0 before allocate(). */
            [[nodiscard]] std::size_t slots() const noexcept;

            /** @brief Returns the `[B * M, 4]` corners in pixels. */
            [[nodiscard]] const SushiBLAS::Tensor& boxes() const noexcept;

            /** @brief Returns the `[B * M]` INT32 classes. */
            [[nodiscard]] const SushiBLAS::Tensor& labels() const noexcept;

            /** @brief Returns the `[B]` image weights. */
            [[nodiscard]] const SushiBLAS::Tensor& weights() const noexcept;

        private:
            /// @brief Holds the images of a batch.
            std::size_t images_ = 0;

            /// @brief Holds the box slots of an image.
            std::size_t slots_ = 0;

            /// @brief Holds the corners the kernels read.
            SushiBLAS::Tensor boxes_;

            /// @brief Holds the classes the kernels read.
            SushiBLAS::Tensor labels_;

            /// @brief Holds the image weights the kernels read.
            SushiBLAS::Tensor weights_;

            /// @brief Holds whether weights_ holds the weights of a batch, not ones.
            bool weighted_ = false;

            /// @brief Holds the corners write() copies.
            std::vector<float> staged_boxes_;

            /// @brief Holds the classes write() copies.
            std::vector<std::int32_t> staged_labels_;
    };

} // namespace SushiAI::Vision::Training
