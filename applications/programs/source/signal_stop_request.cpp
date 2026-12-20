/**************************************************************************/
/* signal_stop_request.cpp                                                */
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
 * @file signal_stop_request.cpp
 * @brief Installs the handler of the interrupt and termination signals and reads its flag.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "Ending a run from outside".
 */

#include "signal_stop_request.hpp"

#include <atomic>
#include <csignal>
#include <new>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            static_assert(std::atomic<int>::is_always_lock_free,
                          "a signal handler may write a lock-free atomic and nothing else");

            /** @brief Holds 1 from the first signal on; the handler writes it. */
            std::atomic<int> stop_flag{0};

            /** @brief Holds whether a SignalStopRequest has the two signals. */
            std::atomic<bool> signals_held{false};

            /**
             * @brief Notes the signal and gives it its default action back, so the next one
             *        ends the process.
             */
            extern "C" void note_stop_signal(int signal_number)
            {
                stop_flag.store(1);
                std::signal(signal_number, SIG_DFL);
            }
        } // namespace

        Result<std::unique_ptr<SignalStopRequest>> SignalStopRequest::make() noexcept
        {
            SA_FAIL_IF(signals_held.exchange(true), StatusCode::Busy,
                       "the interrupt and termination signals already end another run");
            stop_flag.store(0);
            const Handler previous_interrupt = std::signal(SIGINT, &note_stop_signal);
            const Handler previous_terminate = previous_interrupt == SIG_ERR
                ? SIG_ERR
                : std::signal(SIGTERM, &note_stop_signal);
            if (previous_terminate == SIG_ERR)
            {
                if (previous_interrupt != SIG_ERR)
                    std::signal(SIGINT, previous_interrupt);
                signals_held.store(false);
            }
            SA_FAIL_IF(previous_terminate == SIG_ERR, StatusCode::DeviceFailed,
                       "the process refused a handler for its interrupt or termination signal");
            std::unique_ptr<SignalStopRequest> made(
                new (std::nothrow) SignalStopRequest(previous_interrupt, previous_terminate));
            if (made == nullptr)
            {
                std::signal(SIGINT, previous_interrupt);
                std::signal(SIGTERM, previous_terminate);
                signals_held.store(false);
            }
            SA_FAIL_IF(made == nullptr, StatusCode::OutOfMemory,
                       "no memory for the stop request of a run");
            return Result<std::unique_ptr<SignalStopRequest>>(std::move(made));
        }

        SignalStopRequest::SignalStopRequest(Handler previous_interrupt,
                                             Handler previous_terminate) noexcept
            : previous_interrupt_(previous_interrupt), previous_terminate_(previous_terminate)
        {

        }

        SignalStopRequest::~SignalStopRequest()
        {
            std::signal(SIGINT, previous_interrupt_);
            std::signal(SIGTERM, previous_terminate_);
            signals_held.store(false);
        }

        bool SignalStopRequest::is_requested() const noexcept
        {
            return stop_flag.load() != 0;
        }
    } // namespace Apps
} // namespace SushiAI
