/**************************************************************************/
/* vision_c.h                                                             */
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
 * @file vision_c.h
 * @brief Declares the pure-C ABI of SushiAI::vision_c for SYCL-free vision inference.
 * @author Mustafa Garip
 */

#ifndef SUSHIAI_C_API_VISION_C_H
#define SUSHIAI_C_API_VISION_C_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(SUSHIAI_VISION_C_EXPORTS)
#define SUSHIAI_VISION_C_API __declspec(dllexport)
#elif defined(SUSHIAI_VISION_C_STATIC)
#define SUSHIAI_VISION_C_API
#else
#define SUSHIAI_VISION_C_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) && __GNUC__ >= 4
#define SUSHIAI_VISION_C_API __attribute__((visibility("default")))
#else
#define SUSHIAI_VISION_C_API
#endif

/** @brief ABI version exported by sushiai_abi_version(). */
#define SUSHIAI_VISION_ABI_VERSION 2u

#ifdef __cplusplus
extern "C"
{
#endif

    /** @brief Status codes returned by SushiAI::vision_c entry points. */
    typedef enum
    {
        SUSHIAI_VISION_OK = 0,               /**< Call succeeded. */
        SUSHIAI_VISION_INVALID_ARGUMENT = 1, /**< Null pointer or out-of-range value. */
        SUSHIAI_VISION_FILE_NOT_FOUND = 2,   /**< Model or weight file does not exist. */
        SUSHIAI_VISION_INVALID_MODEL = 3,    /**< Model or task description is malformed. */
        SUSHIAI_VISION_UNSUPPORTED = 4,      /**< Requested feature or device is unsupported. */
        SUSHIAI_VISION_BUFFER_TOO_SMALL = 5, /**< Caller output buffer was too small. */
        SUSHIAI_VISION_RUNTIME_ERROR = 6     /**< Runtime, allocation or execution failure. */
    } sushiai_vision_status_t;

    /** @brief Channel order of an 8-bit 3-channel input frame. */
    typedef enum
    {
        SUSHIAI_PIXEL_RGB8 = 0, /**< Red, green, blue bytes per pixel. */
        SUSHIAI_PIXEL_BGR8 = 1  /**< Blue, green, red bytes per pixel. */
    } sushiai_pixel_format_t;

    /** @brief Execution device filter passed to sushiai_runtime_create(). */
    typedef enum
    {
        SUSHIAI_DEVICE_AUTO = 0, /**< Accept GPU, CPU and accelerators. */
        SUSHIAI_DEVICE_GPU = 1,  /**< Accept GPU devices only. */
        SUSHIAI_DEVICE_CPU = 2   /**< Accept CPU devices only. */
    } sushiai_device_kind_t;

    /** @brief Element type the forward pass of a detector computes in. */
    typedef enum
    {
        SUSHIAI_PRECISION_FP32 = 0, /**< The element type of the model file. */
        SUSHIAI_PRECISION_FP16 = 1  /**< Half, from a converted copy of the weights. */
    } sushiai_precision_t;

    /** @brief Non-owning view over an 8-bit HWC image frame with arbitrary row stride. */
    typedef struct
    {
        const uint8_t* data;           /**< First byte of row 0. */
        int32_t width;                 /**< Columns in pixels. */
        int32_t height;                /**< Rows in pixels. */
        int32_t channels;              /**< Channels per pixel (1 to 4). */
        size_t row_stride_bytes;       /**< Bytes between row starts; 0 means width * channels. */
        sushiai_pixel_format_t format; /**< Channel order for 3-channel frames. */
    } sushiai_frame_view_t;

    /** @brief One detected object in clipped source-frame pixel coordinates. */
    typedef struct
    {
        float x1;         /**< Left edge in source pixels. */
        float y1;         /**< Top edge in source pixels. */
        float x2;         /**< Right edge in source pixels. */
        float y2;         /**< Bottom edge in source pixels. */
        float score;      /**< Confidence in [0, 1]. */
        int32_t class_id; /**< Non-negative class index. */
    } sushiai_detection_t;

    /** @brief Optional overrides for sushiai_detector_create(). */
    typedef struct
    {
        float score_threshold;       /**< < 0 keeps model task default. */
        float suppression_threshold; /**< < 0 keeps model task default. */
        int32_t class_agnostic_nms;  /**< -1 keeps default, 0 class-aware, 1 class-agnostic. */
        int32_t max_detections;      /**< <= 0 keeps library default (300). */
        int32_t precision;           /**< A sushiai_precision_t value. */
    } sushiai_detector_options_t;

    /** @brief Opaque handle owning a SushiRuntime::Runtime and SushiBLAS::Engine. */
    typedef struct sushiai_runtime_s* sushiai_runtime_t;

    /** @brief Opaque handle owning a compiled DetectionSession. */
    typedef struct sushiai_detector_s* sushiai_detector_t;

    /** @brief Returns the compiled ABI version of this shared library. */
    SUSHIAI_VISION_C_API uint32_t sushiai_abi_version(void);

    /** @brief Returns the calling thread's last error message, or an empty string. */
    SUSHIAI_VISION_C_API const char* sushiai_vision_last_error(void);

    /** @brief Returns a sushiai_detector_options_t populated with task-default sentinels. */
    SUSHIAI_VISION_C_API sushiai_detector_options_t sushiai_detector_options_default(void);

    /**
     * @brief Creates one shared SushiAI runtime and engine filtered by @p device.
     * @param out_runtime Receives the new runtime handle on SUSHIAI_VISION_OK.
     */
    SUSHIAI_VISION_C_API sushiai_vision_status_t sushiai_runtime_create(
        sushiai_device_kind_t device, sushiai_runtime_t* out_runtime);

    /** @brief Destroys a runtime handle; NULL is ignored. */
    SUSHIAI_VISION_C_API void sushiai_runtime_destroy(sushiai_runtime_t runtime);

    /**
     * @brief Loads and compiles a detection model on @p runtime.
     * @param runtime Must outlive the returned detector handle.
     * @param options Optional overrides; NULL uses model task defaults and
     *                SUSHIAI_PRECISION_FP32. An unknown precision is refused.
     * @param out_detector Receives the new detector handle on SUSHIAI_VISION_OK.
     */
    SUSHIAI_VISION_C_API sushiai_vision_status_t sushiai_detector_create(
        sushiai_runtime_t runtime, const char* model_json_path, const char* weights_sushi_path,
        const sushiai_detector_options_t* options, sushiai_detector_t* out_detector);

    /**
     * @brief Runs detection on @p frame and writes up to @p max_detections results.
     * @param out_count Receives the number of detections written (or total available when
     *                  returning SUSHIAI_VISION_BUFFER_TOO_SMALL).
     */
    SUSHIAI_VISION_C_API sushiai_vision_status_t sushiai_detector_detect(
        sushiai_detector_t detector, const sushiai_frame_view_t* frame,
        sushiai_detection_t* out_detections, size_t max_detections, size_t* out_count);

    /** @brief Destroys a detector handle; NULL is ignored. */
    SUSHIAI_VISION_C_API void sushiai_detector_destroy(sushiai_detector_t detector);

#ifdef __cplusplus
}
#endif

#endif /* SUSHIAI_C_API_VISION_C_H */
