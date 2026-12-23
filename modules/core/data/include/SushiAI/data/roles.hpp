/**************************************************************************/
/* roles.hpp                                                              */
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
 * @file roles.hpp
 * @brief Declares the names of the target roles more than one module reads.
 * @author Mustafa Garip
 */

#pragma once

#include <string_view>

namespace SushiAI
{
    namespace Data
    {
        /** @brief Names the role that holds one class index per sample. */
        inline constexpr std::string_view K_ROLE_LABELS = "labels";

        /** @brief Names the role that holds four box coordinates per object slot. */
        inline constexpr std::string_view K_ROLE_BOXES = "boxes";

        /** @brief Names the role that holds one class index per object slot. */
        inline constexpr std::string_view K_ROLE_CLASSES = "classes";

        /** @brief Names the role that holds 1 for an object slot in use and 0 for padding. */
        inline constexpr std::string_view K_ROLE_VALID = "valid";

        /** @brief Names the role that holds one class index per pixel. */
        inline constexpr std::string_view K_ROLE_MASK = "mask";

        /** @brief Names the role that holds the real numbers a sample regresses to. */
        inline constexpr std::string_view K_ROLE_VALUES = "values";

        /**
         * @brief Names the role that holds how a source image sits in its sample.
         *
         * Six floats per sample: the source height and width, then the scale and the offset of
         * each axis, the column first.
         */
        inline constexpr std::string_view K_ROLE_FIT = "fit";

        /**
         * @brief Names the role that holds 1 for a sample a loss keeps and 0 for one it drops.
         *
         * One float32 per sample, or k of them when a sample carries k types.
         */
        inline constexpr std::string_view K_ROLE_TYPE_MASK = "type_mask";

        /** @brief Names the role of [C] class weights per sample that replace its label. */
        inline constexpr std::string_view K_ROLE_SOFT_LABELS = "soft_labels";

        /** @brief Names the role of one float32 per sample that scales its loss. */
        inline constexpr std::string_view K_ROLE_SAMPLE_WEIGHT = "sample_weight";

        /** @brief Names the [C] quality of each class of a sample, each in [0, 1]. */
        inline constexpr std::string_view K_ROLE_QUALITY_TARGETS = "quality_targets";

        /** @brief Names the view of the inputs a teacher reads instead of the student's. */
        inline constexpr std::string_view K_ROLE_TEACHER_INPUTS = "teacher_inputs";

        /** @brief Names the class logits a teacher computed for each sample. */
        inline constexpr std::string_view K_ROLE_TEACHER_LOGITS = "teacher_logits";

    } // namespace Data
} // namespace SushiAI
