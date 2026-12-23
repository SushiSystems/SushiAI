/**************************************************************************/
/* mix_rows.cpp                                                           */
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
 * @file mix_rows.cpp
 * @brief Implements the pairing of row i with row n-1-i in inputs and targets.
 * @author Mustafa Garip
 */

#include "mix_rows.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/data/roles.hpp>

namespace SushiAI::Data::Mixing
{
    namespace
    {
        /** @brief Returns the elements each row of @p tensor holds. */
        [[nodiscard]] std::int64_t row_size(const SushiBLAS::Tensor& tensor) noexcept
        {
            return tensor.num_elements / tensor.shape[0];
        }

        /** @brief Returns whether @p target is one integer class per sample. */
        [[nodiscard]] bool is_index_labels(const TargetDescription& target) noexcept
        {
            return target.role == K_ROLE_LABELS && target.dtype == DType::Int32 &&
                   target.sample_shape.rank() == 0 && target.classes > 1;
        }

        /** @brief Returns whether @p target is a float role a blend weighs. */
        [[nodiscard]] bool is_blendable(const TargetDescription& target) noexcept
        {
            return target.dtype == DType::Float32 &&
                   (target.role == K_ROLE_LABELS || target.role == K_ROLE_SOFT_LABELS ||
                    target.role == K_ROLE_VALUES || target.role == K_ROLE_SAMPLE_WEIGHT);
        }

        /** @brief Writes w a + (1 - w) b over @p count values. */
        void blend(const float* a, const float* b, double weight, std::int64_t count,
                   float* out) noexcept
        {
            const auto own = static_cast<float>(weight);
            const float other = 1.0f - own;
            for (std::int64_t i = 0; i < count; ++i)
                out[i] = own * a[i] + other * b[i];
        }

        /** @brief Copies the region of @p from over @p to, both @p width x @p channels rows. */
        template <typename T>
        void paste(const T* from, const Region& region, std::int64_t width, std::int64_t channels,
                   T* to) noexcept
        {
            for (std::int64_t y = region.top; y < region.top + region.height; ++y)
            {
                const std::int64_t at = (y * width + region.left) * channels;
                std::memcpy(to + at, from + at,
                            static_cast<std::size_t>(region.width * channels) * sizeof(T));
            }
        }

        /** @brief Writes the soft labels of each pair from its two integer labels. */
        [[nodiscard]] Status soften(const SushiBLAS::Tensor& labels, double weight,
                                    SushiBLAS::Tensor& soft, std::string_view unit) noexcept
        {
            const std::int64_t rows = soft.shape[0];
            const std::int64_t classes = row_size(soft);
            const std::int32_t* const index = labels.data_as<std::int32_t>();
            float* const out = soft.data_as<float>();

            std::fill(out, out + rows * classes, 0.0f);
            for (std::int64_t row = 0; row < rows; ++row)
            {
                const std::int32_t own = index[row];
                const std::int32_t other = index[rows - 1 - row];
                SA_FAIL_IF(own < 0 || own >= classes || other < 0 || other >= classes,
                           StatusCode::Incompatible,
                           "{}: a label of row {} or {} is outside [0, {})", unit, row,
                           rows - 1 - row, classes);
                out[row * classes + own] += static_cast<float>(weight);
                out[row * classes + other] += static_cast<float>(1.0 - weight);
            }

            return Status();
        }
    } // namespace

    Status check_settings(double alpha, const BatchGate& gate, std::string_view unit) noexcept
    {
        SA_FAIL_IF(!(alpha > 0.0), StatusCode::InvalidDescription,
                   "{}: an alpha of {} is not positive", unit, alpha);
        SA_FAIL_IF(!(gate.probability >= 0.0f && gate.probability <= 1.0f) ||
                       gate.start_epoch < 0 || gate.close_epochs < 0,
                   StatusCode::InvalidDescription,
                   "{}: a probability of {} from epoch {} with {} closed epochs is outside "
                   "[0, 1] or negative",
                   unit, gate.probability, gate.start_epoch, gate.close_epochs);
        return Status();
    }

    bool is_open(const BatchGate& gate, const BatchDraw& draw, double u) noexcept
    {
        const bool is_closed = gate.close_epochs > 0 && draw.epochs > 0 &&
                               draw.epoch >= draw.epochs - gate.close_epochs;
        return draw.epoch >= gate.start_epoch && !is_closed &&
               u < static_cast<double>(gate.probability);
    }

    Result<std::vector<TargetDescription>> describe_mixed(
        const InputDescription& input, const std::vector<TargetDescription>& targets, bool pastes,
        std::string_view unit) noexcept
    {
        SA_FAIL_IF(input.dtype != DType::Float32, StatusCode::Incompatible,
                   "{}: inputs of {} cannot be mixed; they are float32", unit,
                   dtype_name(input.dtype));
        SA_FAIL_IF(pastes && input.sample_shape.rank() != 3, StatusCode::Incompatible,
                   "{}: a sample of shape {} is no [H, W, C] image", unit,
                   input.sample_shape.to_string());

        return SushiAI::Detail::guard_value(
            SushiAI::Detail::SeamPhase::Allocate,
            [&]() -> Result<std::vector<TargetDescription>>
        {
            std::vector<TargetDescription> published = targets;
            std::int64_t soft_classes = 0;
            for (const TargetDescription& target : targets)
            {
                if (is_index_labels(target))
                {
                    soft_classes = target.classes;
                    continue;
                }

                const bool is_mask = target.role == K_ROLE_MASK && target.dtype == DType::Int32 &&
                                     input.sample_shape.rank() == 3 &&
                                     target.sample_shape ==
                                         Shape{input.sample_shape[0], input.sample_shape[1]};
                SA_FAIL_IF(!is_blendable(target) && !(pastes && is_mask),
                           StatusCode::InvalidDescription,
                           "{}: the target '{}' of {} {} per sample cannot be mixed", unit,
                           target.role, dtype_name(target.dtype), target.sample_shape.to_string());
            }

            if (soft_classes > 0 && find_target(targets, K_ROLE_SOFT_LABELS) == nullptr)
            {
                published.push_back(TargetDescription{std::string(K_ROLE_SOFT_LABELS),
                                                      Shape{soft_classes}, DType::Float32,
                                                      soft_classes});
            }

            return Result<std::vector<TargetDescription>>(std::move(published));
        });
    }

    Status mix_rows(const Batch& source, const Mix& mix, Batch& batch,
                    std::string_view unit) noexcept
    {
        const std::int64_t rows = source.inputs.shape[0];
        const std::int64_t size = row_size(source.inputs);
        const float* const in = source.inputs.data_as<float>();
        float* const out = batch.inputs.data_as<float>();

        for (std::int64_t row = 0; row < rows; ++row)
        {
            const float* const own = in + row * size;
            const float* const other = in + (rows - 1 - row) * size;
            float* const written = out + row * size;
            if (mix.region.has_value())
            {
                std::memcpy(written, own, static_cast<std::size_t>(size) * sizeof(float));
                paste(other, *mix.region, source.inputs.shape[2], source.inputs.shape[3],
                      written);
            }
            else if (mix.weight < 1.0)
                blend(own, other, mix.weight, size, written);
            else
                std::memcpy(written, own, static_cast<std::size_t>(size) * sizeof(float));
        }

        for (BatchTarget& target : batch.targets)
        {
            const BatchTarget* const held = find_target(source.targets, target.role);
            if (held == nullptr)
            {
                const BatchTarget* const labels = find_target(source.targets, K_ROLE_LABELS);
                SA_FAIL_IF(target.role != K_ROLE_SOFT_LABELS || labels == nullptr,
                           StatusCode::Incompatible, "{}: the batch holds no '{}'", unit,
                           target.role);
                SA_TRY(soften(labels->values, mix.weight, target.values, unit));
                continue;
            }

            const std::int64_t width = row_size(held->values);
            for (std::int64_t row = 0; row < rows; ++row)
            {
                const std::int64_t partner = rows - 1 - row;
                if (held->values.dtype == DType::Float32)
                {
                    const float* const values = held->values.data_as<float>();
                    blend(values + row * width, values + partner * width, mix.weight, width,
                          target.values.data_as<float>() + row * width);
                    continue;
                }

                const std::int32_t* const values = held->values.data_as<std::int32_t>();
                std::int32_t* const written = target.values.data_as<std::int32_t>() + row * width;
                const bool takes_partner = target.role == K_ROLE_LABELS && mix.weight < 0.5;
                std::memcpy(written, values + (takes_partner ? partner : row) * width,
                            static_cast<std::size_t>(width) * sizeof(std::int32_t));
                if (target.role == K_ROLE_MASK && mix.region.has_value())
                    paste(values + partner * width, *mix.region, held->values.shape[2], 1,
                          written);
            }
        }

        return Status();
    }
} // namespace SushiAI::Data::Mixing
