/**************************************************************************/
/* signal_stop_request.hpp                                                */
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
 * @file signal_stop_request.hpp
 * @brief Declares the stop request that the interrupt and termination signals raise.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "Ending a run from outside".
 */

#pragma once

#include <memory>

#include <SushiAI/failure/result.hpp>

#include "stop_request.hpp"

namespace SushiAI
{
    namespace Apps
    {
        /**
         * @class SignalStopRequest
         * @brief Holds SIGINT and SIGTERM of the process while it lives and reports the first
         *        one that arrives; a second one ends the process as it would without it.
         */
        class SignalStopRequest final : public StopRequest
        {
            public:
                /**
                 * @brief Takes the two signals of the process and clears the request.
                 * @return The request; Busy while another one holds the signals; or
                 *         DeviceFailed when the process refuses a handler.
                 */
                [[nodiscard]] static Result<std::unique_ptr<SignalStopRequest>> make() noexcept;

                /** @brief Gives each signal back the handler it had before make(). */
                ~SignalStopRequest() override;

                SignalStopRequest(const SignalStopRequest&) = delete;
                SignalStopRequest& operator=(const SignalStopRequest&) = delete;
                SignalStopRequest(SignalStopRequest&&) = delete;
                SignalStopRequest& operator=(SignalStopRequest&&) = delete;

                /** @brief Returns whether one of the two signals has arrived since make(). */
                [[nodiscard]] bool is_requested() const noexcept override;

            private:
                /** @brief Names the type of a signal handler. */
                using Handler = void (*)(int);

                /** @brief Stores the handlers the two signals had before make(). */
                SignalStopRequest(Handler previous_interrupt, Handler previous_terminate) noexcept;

                /** @brief Holds the handler SIGINT had before make(). */
                Handler previous_interrupt_;

                /** @brief Holds the handler SIGTERM had before make(). */
                Handler previous_terminate_;
        };
    } // namespace Apps
} // namespace SushiAI
