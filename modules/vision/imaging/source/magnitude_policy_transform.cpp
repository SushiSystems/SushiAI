/**************************************************************************/
/* magnitude_policy_transform.cpp                                         */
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
 * @file magnitude_policy_transform.cpp
 * @brief Implements the draw of operations and the value each magnitude bin means.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/magnitude_policy_transform.hpp>

#include <array>
#include <cmath>
#include <utility>

#include <SushiAI/seam/seam.hpp>

#include "policy_operations.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        using Operation = Detail::PolicyOperation;

        constexpr std::int32_t K_LAST_BIN = 30;

        constexpr std::int32_t K_MAX_OPERATIONS = 16;

        constexpr std::array<Operation, 14> K_OPERATIONS = {
            Operation::Identity,   Operation::ShearX,       Operation::ShearY,
            Operation::TranslateX, Operation::TranslateY,   Operation::Rotate,
            Operation::Brightness, Operation::Color,        Operation::Contrast,
            Operation::Sharpness,  Operation::Posterize,    Operation::Solarize,
            Operation::AutoContrast, Operation::Equalize};

        /** @brief Returns whether an operation's value takes a drawn sign. */
        [[nodiscard]] bool is_signed(Operation operation) noexcept
        {
            return Detail::is_geometric(operation) || operation == Operation::Brightness ||
                   operation == Operation::Color || operation == Operation::Contrast ||
                   operation == Operation::Sharpness;
        }

        /** @brief Returns the value bin @p bin of @p operation means over @p size. */
        [[nodiscard]] float value_of(Operation operation, std::int32_t bin, PolicyRanges ranges,
                                     ImageSize size) noexcept
        {
            const bool is_wide = ranges == PolicyRanges::Wide;
            const float share = static_cast<float>(bin) / static_cast<float>(K_LAST_BIN);
            switch (operation)
            {
                case Operation::ShearX:
                case Operation::ShearY:
                    return share * (is_wide ? 0.99f : 0.3f);
                case Operation::TranslateX:
                    return share * (is_wide ? 32.0f
                                            : 150.0f / 331.0f * static_cast<float>(size.width));
                case Operation::TranslateY:
                    return share * (is_wide ? 32.0f
                                            : 150.0f / 331.0f * static_cast<float>(size.height));
                case Operation::Rotate:
                    return share * (is_wide ? 135.0f : 30.0f);
                case Operation::Posterize:
                    return 8.0f - std::round(share * (is_wide ? 6.0f : 4.0f));
                case Operation::Solarize:
                    return std::round(255.0f * (1.0f - share));
                default:
                    return share * (is_wide ? 0.99f : 0.9f);
            }
        }
    } // namespace

    struct MagnitudePolicyTransform::Scratch
    {
        Detail::PolicyScratch buffers;
    };

    MagnitudePolicyTransform::MagnitudePolicyTransform(const MagnitudePolicySettings& settings,
                                                       std::unique_ptr<Scratch> scratch) noexcept
        : settings_(settings), scratch_(std::move(scratch))
    {

    }

    MagnitudePolicyTransform::~MagnitudePolicyTransform() = default;

    Result<std::unique_ptr<MagnitudePolicyTransform>> MagnitudePolicyTransform::make(
        const MagnitudePolicySettings& settings) noexcept
    {
        SA_FAIL_IF(settings.operations < 1 || settings.operations > K_MAX_OPERATIONS ||
                       settings.magnitude < -1 || settings.magnitude > K_LAST_BIN,
                   StatusCode::InvalidDescription,
                   "MagnitudePolicyTransform: {} operations at magnitude {} are outside [1, {}] "
                   "and [-1, {}]",
                   settings.operations, settings.magnitude, K_MAX_OPERATIONS, K_LAST_BIN);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<MagnitudePolicyTransform>(
                new MagnitudePolicyTransform(settings, std::make_unique<Scratch>()));
        });
    }

    Status MagnitudePolicyTransform::apply(SampleCanvas& canvas, Random& random) noexcept
    {
        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
        {
            for (std::int32_t i = 0; i < settings_.operations; ++i)
            {
                const Operation operation =
                    K_OPERATIONS[random.index(static_cast<std::uint32_t>(K_OPERATIONS.size()))];
                const std::int32_t bin =
                    settings_.magnitude >= 0
                        ? settings_.magnitude
                        : static_cast<std::int32_t>(random.index(K_LAST_BIN + 1));
                float value = value_of(operation, bin, settings_.ranges, canvas.image.size());
                if (random.bernoulli(0.5f) && is_signed(operation))
                    value = -value;
                Detail::apply_operation(operation, value, canvas, settings_.fill_value,
                                        scratch_->buffers);
            }
            return Status();
        });
    }
    Status MagnitudePolicyTransform::check_content(const SampleContent&) const noexcept
    {
        return Status();
    }
} // namespace SushiAI::Vision::Imaging
