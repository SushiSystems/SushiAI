/**************************************************************************/
/* held_schedule.hpp                                                      */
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
 * @file held_schedule.hpp
 * @brief Defines the schedule of a run that holds one curve of any type.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/rate_schedule.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Optim
    {
        namespace Detail
        {
            /**
             * @class HeldSchedule
             * @brief Gives a run the rates of one curve, and writes the section of that curve.
             * @tparam Curve A copyable type with a base_rate field, rate_at(std::int64_t) and
             *         describe(), such as CosineSchedule.
             */
            template<typename Curve>
            class HeldSchedule final : public RateSchedule
            {
                public:
                    /** @brief Names the function that writes the section of a Curve. */
                    using Writer = Result<Config::Value> (*)(const Curve&);

                    /**
                     * @brief Holds @p curve, the type its section states and its writer.
                     * @pre @p curve passed the validation of its type, and @p type is a
                     *      literal that outlives the schedule.
                     */
                    HeldSchedule(Curve curve, std::string_view type, Writer write) noexcept
                        : curve_(std::move(curve)), type_(type), write_(write)
                    {

                    }

                    /** @brief Returns the rate the curve gives update @p iteration. */
                    [[nodiscard]] double rate_at(std::int64_t iteration) const noexcept override
                    {
                        return curve_.rate_at(iteration);
                    }

                    /** @brief Returns the base_rate of the curve. */
                    [[nodiscard]] double base_rate() const noexcept override
                    {
                        return curve_.base_rate;
                    }

                    /** @brief Returns the "type" the section of the curve states. */
                    [[nodiscard]] std::string_view type_name() const noexcept override
                    {
                        return type_;
                    }

                    /** @brief Returns the line the curve prints for itself. */
                    [[nodiscard]] std::string describe() const noexcept override
                    {
                        return curve_.describe();
                    }

                    /** @brief Writes the curve as its schedule section. */
                    [[nodiscard]] Result<Config::Value> to_config() const noexcept override
                    {
                        return write_(curve_);
                    }

                private:
                    /// @brief The curve whose rates the run reads.
                    Curve curve_;

                    /// @brief The "type" the section of the curve states.
                    std::string_view type_;

                    /// @brief Writes the section of the curve.
                    Writer write_;
            };

            /**
             * @brief Returns @p curve as the schedule of a run.
             * @pre @p curve passed the validation of its type.
             * @return The schedule, or OutOfMemory when it cannot be allocated.
             */
            template<typename Curve>
            [[nodiscard]] Result<std::unique_ptr<RateSchedule>> hold_schedule(
                Curve curve, std::string_view type,
                typename HeldSchedule<Curve>::Writer write) noexcept
            {
                return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate, [&]()
                {
                    return std::unique_ptr<RateSchedule>(
                        new HeldSchedule<Curve>(std::move(curve), type, write));
                });
            }

        } // namespace Detail
    } // namespace Optim
} // namespace SushiAI
