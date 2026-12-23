/**************************************************************************/
/* augmix_transform.cpp                                                   */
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
 * @file augmix_transform.cpp
 * @brief Implements AugMix's chains, their Dirichlet sum and the Beta blend.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/augmix_transform.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <utility>
#include <vector>

#include <SushiAI/seam/seam.hpp>

#include "adjustments.hpp"
#include "policy_operations.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        using Operation = Detail::PolicyOperation;

        constexpr std::int32_t K_MAX_WIDTH = 8;

        constexpr std::array<Operation, 9> K_OPERATIONS = {
            Operation::AutoContrast, Operation::Equalize,   Operation::Posterize,
            Operation::Rotate,       Operation::Solarize,   Operation::ShearX,
            Operation::ShearY,       Operation::TranslateX, Operation::TranslateY};

        /** @brief Returns the value of @p operation at a drawn level, as the paper maps it. */
        [[nodiscard]] float value_of(Operation operation, std::int32_t severity, ImageSize size,
                                     Random& random) noexcept
        {
            const float level = random.uniform(0.1f, static_cast<float>(severity));
            const float sign = random.bernoulli(0.5f) ? -1.0f : 1.0f;
            switch (operation)
            {
                case Operation::Posterize:
                    return 4.0f - std::floor(level * 4.0f / 10.0f);
                case Operation::Solarize:
                    return 256.0f - std::floor(level * 256.0f / 10.0f);
                case Operation::Rotate:
                    return sign * std::floor(level * 30.0f / 10.0f);
                case Operation::ShearX:
                case Operation::ShearY:
                    return sign * level * 0.3f / 10.0f;
                case Operation::TranslateX:
                    return sign * std::floor(level * static_cast<float>(size.width) / 30.0f);
                case Operation::TranslateY:
                    return sign * std::floor(level * static_cast<float>(size.height) / 30.0f);
                default:
                    return 0.0f;
            }
        }
    } // namespace

    struct AugMixTransform::Scratch
    {
        SampleCanvas chain;
        Detail::PolicyScratch buffers;
        std::vector<float> sum;
    };

    AugMixTransform::AugMixTransform(const AugMixSettings& settings,
                                     std::unique_ptr<Scratch> scratch) noexcept
        : settings_(settings), scratch_(std::move(scratch))
    {

    }

    AugMixTransform::~AugMixTransform() = default;

    Result<std::unique_ptr<AugMixTransform>> AugMixTransform::make(
        const AugMixSettings& settings) noexcept
    {
        SA_FAIL_IF(settings.width < 1 || settings.width > K_MAX_WIDTH || settings.severity < 1 ||
                       settings.severity > 10,
                   StatusCode::InvalidDescription,
                   "AugMixTransform: a width of {} and a severity of {} are outside [1, {}] and "
                   "[1, 10]",
                   settings.width, settings.severity, K_MAX_WIDTH);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<AugMixTransform>(
                new AugMixTransform(settings, std::make_unique<Scratch>()));
        });
    }

    Status AugMixTransform::check_content(const SampleContent& content) const noexcept
    {
        SA_FAIL_IF(content.boxes || content.masks, StatusCode::Unsupported,
                   "AugMixTransform: a sample with boxes or a mask cannot be blended with its "
                   "warps");
        return Status();
    }

    Status AugMixTransform::apply(SampleCanvas& canvas, Random& random) noexcept
    {
        SA_TRY(check_content(SampleContent{canvas.labels.size() != 0, canvas.mask != nullptr}));
        if (settings_.keep_first_copy && canvas.copy == 0)
            return Status();

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
        {
            std::array<float, K_MAX_WIDTH> weights{};
            float total = 0.0f;
            for (std::int32_t i = 0; i < settings_.width; ++i)
            {
                weights[static_cast<std::size_t>(i)] = -std::log(1.0f - random.uniform());
                total += weights[static_cast<std::size_t>(i)];
            }
            const float blend = random.uniform();

            Image& image = canvas.image;
            const std::size_t bytes = image.byte_count();
            std::vector<float>& sum = scratch_->sum;
            sum.assign(bytes, 0.0f);
            SampleCanvas& chain = scratch_->chain;
            for (std::int32_t i = 0; i < settings_.width; ++i)
            {
                chain.image.reset(image.size(), image.channels());
                std::memcpy(chain.image.data(), image.data(), bytes);
                const std::uint32_t depth = 1 + random.index(3);
                for (std::uint32_t step = 0; step < depth; ++step)
                {
                    const Operation operation = K_OPERATIONS[random.index(
                        static_cast<std::uint32_t>(K_OPERATIONS.size()))];
                    const float value = value_of(operation, settings_.severity,
                                                 chain.image.size(), random);
                    Detail::apply_operation(operation, value, chain, 0, scratch_->buffers);
                }

                const float weight = weights[static_cast<std::size_t>(i)] / total;
                const std::uint8_t* const pixels = chain.image.data();
                for (std::size_t p = 0; p < bytes; ++p)
                    sum[p] += weight * static_cast<float>(pixels[p]);
            }

            std::uint8_t* const out = image.data();
            for (std::size_t p = 0; p < bytes; ++p)
            {
                out[p] = Detail::clamp_byte((1.0f - blend) * static_cast<float>(out[p]) +
                                            blend * sum[p]);
            }
            return Status();
        });
    }
} // namespace SushiAI::Vision::Imaging
