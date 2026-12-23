/**************************************************************************/
/* weight_ema.hpp                                                         */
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
 * @file weight_ema.hpp
 * @brief Declares WeightEMA, which keeps a running average of tensors a step updates.
 * @author Mustafa Garip
 * @see modules/core/optim/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/step_recorder.hpp>
#include <SushiAI/graph/step_recording.hpp>
#include <SushiAI/optim/evaluation_weights.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/optim/run_state_keeper.hpp>
#include <SushiAI/optim/step_scalars.hpp>
#include <SushiAI/optim/update_gate.hpp>

namespace SushiAI
{
    class ExecutionBackend;

    namespace Optim
    {
        /** @brief Holds what precedes a tensor's name in the name of its average's record. */
        inline constexpr std::string_view K_EMA_STATE_PREFIX = "ema.";
        /** @brief Names the scalar that counts the updates a weight average has followed. */
        inline constexpr std::string_view K_EMA_UPDATES_STATE = "ema.updates";

        /**
         * @struct EMASlot
         * @brief Names one tensor a weight average follows.
         */
        struct EMASlot
        {
            /** @brief Holds the name of the tensor, such as "0.weight". */
            std::string name;
            /** @brief Shares the live tensor, which the average reads and never writes. */
            SushiBLAS::Tensor source;
        };

        /**
         * @struct EMAOptions
         * @brief Holds how a weight average weighs each update it follows.
         */
        struct EMAOptions
        {
            /** @brief The decay an exponential average rises to; in (0, 1). */
            double decay = 0.9999;
            /** @brief The averaged updates over which the decay rises; 0 holds it at its target. */
            double warmup_tau = 2000.0;
            /** @brief The followed updates between two averaged ones; positive. */
            std::uint64_t update_every = 1;
            /** @brief Whether the average is the uniform mean of the updates it averages. */
            bool swa_mode = false;
            /** @brief The followed updates a uniform mean leaves out at its start. */
            std::uint64_t swa_start_step = 0;
        };

        /**
         * @brief Checks the ranges of @p options.
         * @return InvalidDescription, naming the field, for a decay outside (0, 1), a
         *         warmup_tau that is negative or not finite, or an update_every of 0.
         */
        [[nodiscard]] Status check_ema_options(const EMAOptions& options) noexcept;

        /**
         * @brief Returns the share of the live value in the average at its next update.
         * @param followed The updates followed so far, the next one left out.
         * @pre check_ema_options() accepts @p options.
         * @return 0 for an update the average leaves out, 1 for the first of a uniform mean.
         */
        [[nodiscard]] double ema_weight_at(const EMAOptions& options,
                                           std::uint64_t followed) noexcept;

        /**
         * @brief Describes an average in one line, as the header of a run prints it.
         * @return "exponential, decay D, every N", or "uniform, after update S, every N" for
         *         a uniform mean.
         */
        [[nodiscard]] std::string describe_ema(const EMAOptions& options);

        /**
         * @class WeightEMA
         * @brief Moves a shadow of each tensor towards the tensor after every update of a step.
         */
        class WeightEMA final : public Graph::StepRecorder,
                                public RunStateKeeper,
                                public EvaluationWeights
        {
            public:
                /**
                 * @brief Allocates one shadow per slot and copies the slot's tensor into it.
                 * @param slots At least one, of distinct names and real floating tensors.
                 * @param gate The gate of the step's update, or null; it outlives the
                 *             average, and a step it skips leaves every shadow as it is.
                 * @return The average; InvalidDescription for the slots or the options; or
                 *         the failure of an allocation or the copy.
                 */
                [[nodiscard]] static Result<std::unique_ptr<WeightEMA>> make(
                    ExecutionBackend& backend, std::vector<EMASlot> slots,
                    const EMAOptions& options, const UpdateGate* gate = nullptr) noexcept;

                WeightEMA(const WeightEMA&) = delete;
                WeightEMA& operator=(const WeightEMA&) = delete;
                WeightEMA(WeightEMA&&) = delete;
                WeightEMA& operator=(WeightEMA&&) = delete;
                ~WeightEMA() override = default;

                /**
                 * @brief Records one task per slot that moves its shadow towards its tensor.
                 * @pre One step records it, behind the update its gate was made for.
                 */
                [[nodiscard]] Result<std::size_t> record_into_step(
                    const Graph::StepRecording& recording) override;

                /** @brief Writes the share of the next update where the tasks read it. */
                void before_replay() override;

                /** @brief Counts the update, unless the gate skipped the step. */
                void after_replay() override;

                /**
                 * @brief Appends each shadow as "ema.<name>" and the count as "ema.updates".
                 * @return InvalidDescription while the tensors are exchanged, or OutOfMemory.
                 */
                [[nodiscard]] Status append_run_state(RunState& state) noexcept override;

                /** @brief Takes the count of followed updates from "ema.updates". */
                [[nodiscard]] Status restore_run_scalars(
                    SushiRuntime::span<const StateScalar> scalars) noexcept override;

                /**
                 * @brief Copies every followed tensor into its shadow and sets the count to 0.
                 * @return Success, InvalidDescription while the tensors are exchanged, or the
                 *         failure of the run on @p backend.
                 */
                [[nodiscard]] Status restart(ExecutionBackend& backend) noexcept;

                /**
                 * @brief Exchanges every followed tensor with its shadow, so it holds the average.
                 * @pre No step that records the average replays before leave_evaluation().
                 * @return InvalidDescription when the tensors already hold the averages.
                 */
                [[nodiscard]] Status enter_evaluation(ExecutionBackend& backend) noexcept override;

                /**
                 * @brief Exchanges every followed tensor with its shadow back.
                 * @return InvalidDescription when the tensors hold their own values.
                 */
                [[nodiscard]] Status leave_evaluation(ExecutionBackend& backend) noexcept override;

                /** @brief Returns whether the followed tensors hold the averages at present. */
                [[nodiscard]] bool is_exchanged() const noexcept override { return is_exchanged_; }

                /** @brief Returns how many updates the average has followed. */
                [[nodiscard]] std::uint64_t followed() const noexcept { return followed_; }

                /** @brief Returns the options the average was made with. */
                [[nodiscard]] const EMAOptions& options() const noexcept { return options_; }

                /** @brief Returns each shadow under the name of the tensor it follows. */
                [[nodiscard]] SushiRuntime::span<const StateTensor> averages() const noexcept
                {
                    return SushiRuntime::span<const StateTensor>(shadows_.data(),
                                                                 shadows_.size());
                }

            private:
                /**
                 * @brief Takes the live tensors, their shadows and the buffer of the share.
                 * @param shadows One per source, of its shape and element type, under its name.
                 */
                WeightEMA(std::vector<SushiBLAS::Tensor> sources,
                          std::vector<StateTensor> shadows, StepScalars share,
                          const EMAOptions& options, const UpdateGate* gate) noexcept;

                /** @brief Exchanges the contents of every shadow and the tensor it follows. */
                [[nodiscard]] Status exchange(ExecutionBackend& backend) noexcept;

                /// @brief The live tensors, in slot order.
                std::vector<SushiBLAS::Tensor> sources_;
                /// @brief The shadow of each live tensor, under the tensor's name.
                std::vector<StateTensor> shadows_;
                /// @brief Holds the share of the live value, written before each replay.
                StepScalars share_;
                /// @brief How each update is weighed.
                EMAOptions options_;
                /// @brief The gate whose skipped steps are left out; may be null.
                const UpdateGate* gate_;
                /// @brief The updates followed, a skipped step left out.
                std::uint64_t followed_ = 0;
                /// @brief Whether a step has recorded the average.
                bool is_recorded_ = false;
                /// @brief Whether the followed tensors hold the averages at present.
                bool is_exchanged_ = false;
        };
    } // namespace Optim
} // namespace SushiAI
