/**************************************************************************/
/* vision_c.cpp                                                           */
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
 * @file vision_c.cpp
 * @brief Implements the pure-C ABI of SushiAI::vision_c over Vision::Inference.
 * @author Mustafa Garip
 */

#include <SushiAI/c_api/vision_c.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <SushiBLAS/engine/engine.hpp>
#include <SushiRuntime/api/runtime/runtime.hpp>
#include <SushiRuntime/api/runtime/runtime_config.hpp>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/runtime_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/inference_precision.hpp>
#include <SushiAI/vision/inference/detection_session.hpp>

struct sushiai_runtime_s
{
    SushiRuntime::Runtime runtime;
    std::unique_ptr<SushiBLAS::Engine> engine;
    std::unique_ptr<SushiAI::RuntimeExecutionBackend> backend;
};

struct sushiai_detector_s
{
    std::unique_ptr<SushiAI::Vision::Inference::DetectionSession> session;
    SushiAI::Vision::Inference::DetectOptions options;
    std::vector<SushiAI::Vision::Inference::Detection> buffer;
};

namespace
{
    constexpr std::size_t K_ERROR_BUFFER_BYTES = 512;
    thread_local char g_last_error[K_ERROR_BUFFER_BYTES] = "";

    /** @brief Clears the calling thread's error diagnostic. */
    void clear_error() noexcept
    {
        g_last_error[0] = '\0';
    }

    /** @brief Records an error message on the calling thread and returns @p code. */
    sushiai_vision_status_t fail(sushiai_vision_status_t code, std::string_view message) noexcept
    {
        const std::size_t copy_len = std::min(message.size(), K_ERROR_BUFFER_BYTES - 1);
        std::memcpy(g_last_error, message.data(), copy_len);
        g_last_error[copy_len] = '\0';
        return code;
    }

    /** @brief Maps a SushiAI::StatusCode to a sushiai_vision_status_t. */
    sushiai_vision_status_t map_status(const SushiAI::Status& status) noexcept
    {
        if (status.is_ok())
        {
            clear_error();
            return SUSHIAI_VISION_OK;
        }
        switch (status.code())
        {
            case SushiAI::StatusCode::FileNotFound:
                return fail(SUSHIAI_VISION_FILE_NOT_FOUND, status.message());
            case SushiAI::StatusCode::InvalidFile:
            case SushiAI::StatusCode::InvalidDescription:
            case SushiAI::StatusCode::Incompatible:
                return fail(SUSHIAI_VISION_INVALID_MODEL, status.message());
            case SushiAI::StatusCode::Unsupported:
                return fail(SUSHIAI_VISION_UNSUPPORTED, status.message());
            default:
                return fail(SUSHIAI_VISION_RUNTIME_ERROR, status.message());
        }
    }

    /** @brief Converts a C device kind into a SushiRuntime::RuntimeConfig. */
    bool make_runtime_config(sushiai_device_kind_t device,
                             SushiRuntime::RuntimeConfig& config) noexcept
    {
        config = SushiRuntime::RuntimeConfig{};
        switch (device)
        {
            case SUSHIAI_DEVICE_AUTO:
                config.devices.include_cpu = true;
                config.devices.include_gpu = true;
                config.devices.include_accelerator = true;
                return true;
            case SUSHIAI_DEVICE_GPU:
                config.devices.include_cpu = false;
                config.devices.include_gpu = true;
                config.devices.include_accelerator = false;
                return true;
            case SUSHIAI_DEVICE_CPU:
                config.devices.include_cpu = true;
                config.devices.include_gpu = false;
                config.devices.include_accelerator = false;
                return true;
            default:
                return false;
        }
    }

    /** @brief Converts optional C detector options into Vision::Inference::DetectOptions. */
    SushiAI::Vision::Inference::DetectOptions make_detect_options(
        const sushiai_detector_options_t* raw) noexcept
    {
        SushiAI::Vision::Inference::DetectOptions options;
        if (raw == nullptr)
            return options;

        if (raw->score_threshold >= 0.0f)
            options.score_threshold = raw->score_threshold;
        if (raw->suppression_threshold >= 0.0f)
            options.suppression_threshold = raw->suppression_threshold;
        if (raw->class_agnostic_nms == 0)
            options.class_mode = SushiAI::Vision::Detect::ClassMode::ClassAware;
        else if (raw->class_agnostic_nms == 1)
            options.class_mode = SushiAI::Vision::Detect::ClassMode::ClassAgnostic;
        if (raw->max_detections > 0)
            options.max_detections = raw->max_detections;
        return options;
    }

    /** @brief Returns the policy @p precision names, nothing for fp32, or InvalidDescription. */
    SushiAI::Result<std::optional<SushiAI::Graph::InferencePrecisionPolicy>> make_precision_policy(
        std::int32_t precision)
    {
        SA_FAIL_IF(precision != SUSHIAI_PRECISION_FP32 && precision != SUSHIAI_PRECISION_FP16,
                   SushiAI::StatusCode::InvalidDescription,
                   "unknown sushiai_precision_t value {}", precision);
        std::optional<SushiAI::Graph::InferencePrecisionPolicy> policy;
        if (precision == SUSHIAI_PRECISION_FP16)
        {
            SA_TRY_ASSIGN(policy, SushiAI::Graph::InferencePrecisionPolicy::make(
                                      SushiAI::DType::Half));
        }
        return std::move(policy);
    }
} // namespace

extern "C"
{
    uint32_t sushiai_abi_version(void)
    {
        return SUSHIAI_VISION_ABI_VERSION;
    }

    const char* sushiai_vision_last_error(void)
    {
        return g_last_error;
    }

    sushiai_detector_options_t sushiai_detector_options_default(void)
    {
        sushiai_detector_options_t options;
        options.score_threshold = -1.0f;
        options.suppression_threshold = -1.0f;
        options.class_agnostic_nms = -1;
        options.max_detections = 0;
        options.precision = SUSHIAI_PRECISION_FP32;
        return options;
    }

    sushiai_vision_status_t sushiai_runtime_create(sushiai_device_kind_t device,
                                                   sushiai_runtime_t* out_runtime)
    {
        clear_error();
        if (out_runtime == nullptr)
            return fail(SUSHIAI_VISION_INVALID_ARGUMENT, "out_runtime must not be null");
        *out_runtime = nullptr;

        SushiRuntime::RuntimeConfig config;
        if (!make_runtime_config(device, config))
            return fail(SUSHIAI_VISION_INVALID_ARGUMENT, "unknown sushiai_device_kind_t value");

        try
        {
            auto created = SushiAI::Detail::create_runtime(config);
            if (!created.has_value())
                return map_status(created.status());

            auto handle = std::make_unique<sushiai_runtime_s>(
                sushiai_runtime_s{std::move(created.value()), nullptr, nullptr});
            handle->engine = std::make_unique<SushiBLAS::Engine>(handle->runtime);
            handle->backend =
                std::make_unique<SushiAI::RuntimeExecutionBackend>(handle->runtime, *handle->engine);
            *out_runtime = handle.release();
            return SUSHIAI_VISION_OK;
        }
        catch (const std::exception& exc)
        {
            return fail(SUSHIAI_VISION_RUNTIME_ERROR, exc.what());
        }
        catch (...)
        {
            return fail(SUSHIAI_VISION_RUNTIME_ERROR, "unknown exception in sushiai_runtime_create");
        }
    }

    void sushiai_runtime_destroy(sushiai_runtime_t runtime)
    {
        delete runtime;
    }

    sushiai_vision_status_t sushiai_detector_create(
        sushiai_runtime_t runtime, const char* model_json_path, const char* weights_sushi_path,
        const sushiai_detector_options_t* options, sushiai_detector_t* out_detector)
    {
        clear_error();
        if (out_detector == nullptr)
            return fail(SUSHIAI_VISION_INVALID_ARGUMENT, "out_detector must not be null");
        *out_detector = nullptr;
        if (runtime == nullptr || model_json_path == nullptr || weights_sushi_path == nullptr)
        {
            return fail(SUSHIAI_VISION_INVALID_ARGUMENT,
                        "runtime, model_json_path and weights_sushi_path must not be null");
        }

        try
        {
            const auto policy = make_precision_policy(
                options != nullptr ? options->precision : std::int32_t{SUSHIAI_PRECISION_FP32});
            if (!policy.has_value())
                return fail(SUSHIAI_VISION_INVALID_ARGUMENT, policy.status().message());

            auto session = SushiAI::Vision::Inference::DetectionSession::create(
                *runtime->backend, std::filesystem::path(model_json_path),
                std::filesystem::path(weights_sushi_path),
                policy.value().has_value() ? &*policy.value() : nullptr);
            if (!session.has_value())
                return map_status(session.status());

            auto handle = std::make_unique<sushiai_detector_s>();
            handle->session = std::move(session.value());
            handle->options = make_detect_options(options);
            *out_detector = handle.release();
            return SUSHIAI_VISION_OK;
        }
        catch (const std::exception& exc)
        {
            return fail(SUSHIAI_VISION_RUNTIME_ERROR, exc.what());
        }
        catch (...)
        {
            return fail(SUSHIAI_VISION_RUNTIME_ERROR, "unknown exception in sushiai_detector_create");
        }
    }

    sushiai_vision_status_t sushiai_detector_detect(
        sushiai_detector_t detector, const sushiai_frame_view_t* frame,
        sushiai_detection_t* out_detections, size_t max_detections, size_t* out_count)
    {
        clear_error();
        if (out_count != nullptr)
            *out_count = 0;
        if (detector == nullptr || frame == nullptr || out_count == nullptr)
        {
            return fail(SUSHIAI_VISION_INVALID_ARGUMENT,
                        "detector, frame and out_count must not be null");
        }
        if (out_detections == nullptr && max_detections > 0)
        {
            return fail(SUSHIAI_VISION_INVALID_ARGUMENT,
                        "out_detections is null with non-zero max_detections");
        }
        if (frame->format != SUSHIAI_PIXEL_RGB8 && frame->format != SUSHIAI_PIXEL_BGR8)
        {
            return fail(SUSHIAI_VISION_INVALID_ARGUMENT, "unknown sushiai_pixel_format_t value");
        }

        try
        {
            SushiAI::Vision::Inference::FrameView view;
            view.data = frame->data;
            view.width = frame->width;
            view.height = frame->height;
            view.channels = frame->channels;
            view.row_stride_bytes = frame->row_stride_bytes;
            view.format = frame->format == SUSHIAI_PIXEL_BGR8
                              ? SushiAI::Vision::Inference::PixelFormat::Bgr8
                              : SushiAI::Vision::Inference::PixelFormat::Rgb8;

            const SushiAI::Status status =
                detector->session->detect(view, detector->options, detector->buffer);
            if (!status.is_ok())
                return map_status(status);

            const size_t total = detector->buffer.size();
            const size_t to_copy = std::min(total, max_detections);
            for (size_t i = 0; i < to_copy; ++i)
            {
                const SushiAI::Vision::Inference::Detection& d = detector->buffer[i];
                out_detections[i] = {d.x1, d.y1, d.x2, d.y2, d.score, d.class_id};
            }
            *out_count = total;
            if (total > max_detections)
            {
                return fail(SUSHIAI_VISION_BUFFER_TOO_SMALL,
                            "output buffer smaller than detected object count");
            }
            return SUSHIAI_VISION_OK;
        }
        catch (const std::exception& exc)
        {
            return fail(SUSHIAI_VISION_RUNTIME_ERROR, exc.what());
        }
        catch (...)
        {
            return fail(SUSHIAI_VISION_RUNTIME_ERROR, "unknown exception in sushiai_detector_detect");
        }
    }

    void sushiai_detector_destroy(sushiai_detector_t detector)
    {
        delete detector;
    }
}
