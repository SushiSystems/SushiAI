/**************************************************************************/
/* sweep_fakes.hpp                                                        */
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
 * @file sweep_fakes.hpp
 * @brief Declares the slot, the scalar keeper and the scripted step the range tests share.
 * @author Mustafa Garip
 * @see tests/layers/train/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/optim/run_state_keeper.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/sweep_step.hpp>

namespace SushiAI
{
    /** @brief Holds what the tests of the range test share. */
    namespace SweepTest
    {
        /**
         * @brief Returns a float32 slot "weight" of two elements whose parameter holds ones
         *        and whose gradient holds zeros.
         */
        inline Optim::ParameterSlot make_pair_slot(HostExecutionBackend& backend)
        {
            const std::vector<int64_t> extents = {2};
            const SushiRuntime::span<const int64_t> shape(extents.data(), extents.size());
            Optim::ParameterSlot slot;
            slot.name = "weight";
            slot.parameter = SushiAI::Test::require_value(
                allocate_tensor(backend.engine(), shape, DType::Float32));
            slot.gradient = SushiAI::Test::require_value(
                allocate_tensor(backend.engine(), shape, DType::Float32));
            SushiAI::Test::write_tensor(slot.parameter, std::vector<double>{1.0, 1.0});
            SushiAI::Test::write_tensor(slot.gradient, std::vector<double>{0.0, 0.0});

            return slot;
        }

        /**
         * @class ScalarKeeper
         * @brief Keeps a count and a level as the two scalars of its run state.
         */
        class ScalarKeeper final : public Optim::RunStateKeeper
        {
            public:
                /** @brief Appends "fake.count" and "fake.level". */
                [[nodiscard]] Status append_run_state(Optim::RunState& state) noexcept override
                {
                    state.scalars.push_back(Optim::StateScalar{"fake.count", count});
                    state.scalars.push_back(Optim::StateScalar{"fake.level", level});
                    return Status();
                }

                /** @brief Takes the two scalars from the first two of @p scalars. */
                [[nodiscard]] Status restore_run_scalars(
                    SushiRuntime::span<const Optim::StateScalar> scalars) noexcept override
                {
                    SA_FAIL_IF(scalars.size() != 2, StatusCode::Incompatible,
                               "the fake keeper was given {} scalars", scalars.size());
                    count = std::get<std::uint64_t>(scalars[0].value);
                    level = std::get<double>(scalars[1].value);
                    return Status();
                }

                std::uint64_t count = 0; /**< The count kept. */
                double level = 0.0;      /**< The level kept. */
        };

        /**
         * @class ScriptedStep
         * @brief Returns the losses of a script in order and records the rates it is given.
         */
        class ScriptedStep final : public Train::SweepStep
        {
            public:
                /**
                 * @brief Builds a step that returns @p losses, then 1 for every later call.
                 * @param fails_at The call, from 0, that fails with DeviceFailed; none when it
                 *                 is past every call.
                 */
                explicit ScriptedStep(std::vector<double> losses,
                                      std::size_t fails_at = static_cast<std::size_t>(-1))
                    : losses_(std::move(losses)), fails_at_(fails_at)
                {

                }

                /** @brief Records @p rate and returns the loss of this call. */
                [[nodiscard]] Result<double> run(double rate) noexcept override
                {
                    const std::size_t call = rates.size();
                    rates.push_back(rate);
                    SA_FAIL_IF(call == fails_at_, StatusCode::DeviceFailed,
                               "the scripted step failed at call {}", call);

                    return call < losses_.size() ? losses_[call] : 1.0;
                }

                std::vector<double> rates; /**< The rate of every call, in order. */

            private:
                std::vector<double> losses_; /**< The script. */
                std::size_t fails_at_;       /**< The call that fails. */
        };
    } // namespace SweepTest
} // namespace SushiAI
