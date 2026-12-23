/**************************************************************************/
/* sharpness_perturbation.hpp                                             */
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
 * @file sharpness_perturbation.hpp
 * @brief Declares SAM's ascent: the perturbation of the weights and their exact restore.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <vector>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/step_recorder.hpp>
#include <SushiAI/optim/parameter_slot.hpp>

namespace SushiAI
{
    class ExecutionBackend;

    namespace Optim
    {
        /**
         * @struct SharpnessOptions
         * @brief The hyperparameters of sharpness-aware minimisation.
         */
        struct SharpnessOptions
        {
            /** @brief The radius of the perturbation. */
            double rho = 0.05;
            /** @brief Scales the perturbation of each weight by its magnitude, as ASAM does. */
            bool adaptive = false;
            /** @brief Added to the norm the radius is divided by. */
            double epsilon = 1e-12;
        };

        /**
         * @brief Checks the hyperparameters of a perturbation.
         * @return Success, or InvalidDescription for a rho or an epsilon that is not positive.
         */
        [[nodiscard]] Status check_sharpness_options(const SharpnessOptions& options) noexcept;

        /**
         * @class SharpnessPerturbation
         * @brief Records the two halves of SAM's perturbation into the two passes of a step.
         *
         * ascent() follows the backward pass at theta, keeps theta and adds rho g / (||g|| + eps),
         * with adaptive weights rho theta^2 g / (|| |theta| g || + eps); a non-finite norm adds
         * nothing. restore() leads the second pass's update and copies theta back.
         */
        class SharpnessPerturbation final
        {
            public:
                /**
                 * @brief Allocates the buffers of every slot.
                 * @param slots The trainable slots; their gradients share float32 or float64.
                 */
                [[nodiscard]] static Result<std::unique_ptr<SharpnessPerturbation>> make(
                    ExecutionBackend& backend, const std::vector<ParameterSlot>& slots,
                    SharpnessOptions options) noexcept;

                SharpnessPerturbation(const SharpnessPerturbation&) = delete;
                SharpnessPerturbation& operator=(const SharpnessPerturbation&) = delete;
                SharpnessPerturbation(SharpnessPerturbation&&) = delete;
                SharpnessPerturbation& operator=(SharpnessPerturbation&&) = delete;
                ~SharpnessPerturbation();

                /** @brief Returns the recorder of the first pass, behind its backward pass. */
                [[nodiscard]] Graph::StepRecorder& ascent() noexcept;

                /** @brief Returns the recorder of the second pass, ahead of its update. */
                [[nodiscard]] Graph::StepRecorder& restore() noexcept;

                /**
                 * @brief Copies the kept weights back outside a step, for a second pass that
                 *        failed before restore() ran.
                 * @pre ascent() ran.
                 */
                [[nodiscard]] Status restore_now(ExecutionBackend& backend) noexcept;

            private:
                class Ascent;
                class Restore;

                /** @brief Holds the tensors make() allocated. */
                SharpnessPerturbation(std::vector<ParameterSlot> slots,
                                      std::vector<SushiBLAS::Tensor> backups,
                                      std::vector<SushiBLAS::Tensor> weighted,
                                      SushiRuntime::sushi_ptr<SushiBLAS::Storage> arena,
                                      std::vector<SushiBLAS::Tensor> norm_views,
                                      SushiBLAS::Tensor norms, SushiBLAS::Tensor scale,
                                      SharpnessOptions options);

                /** @brief Records the copy of every kept weight back into its slot. */
                void record_copies(SushiBLAS::TaskRecorder& recorder);

                std::vector<ParameterSlot> slots_;
                std::vector<SushiBLAS::Tensor> backups_;
                /** @brief |theta| g of each slot; empty unless adaptive. */
                std::vector<SushiBLAS::Tensor> weighted_;
                SushiRuntime::sushi_ptr<SushiBLAS::Storage> arena_;
                std::vector<SushiBLAS::Tensor> norm_views_;
                SushiBLAS::Tensor norms_;
                SushiBLAS::Tensor scale_;
                SharpnessOptions options_;
                std::unique_ptr<Ascent> ascent_;
                std::unique_ptr<Restore> restore_;
        };
    } // namespace Optim
} // namespace SushiAI
