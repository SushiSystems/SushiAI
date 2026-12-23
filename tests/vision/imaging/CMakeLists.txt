# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The test program of the module vision/imaging; see cmake/SushiAITestProgram.cmake.

sushiai_add_test_program(OWNER vision/imaging
    SOURCES
        compile_mask_source.cpp
        compile_partner_source.cpp
        compile_partner_transform.cpp
        compile_pixel_transform.cpp
        compile_sample_source.cpp
        compile_spatial_transform.cpp
        test_affine.cpp
        test_affine_nearest.cpp
        test_affine_transform.cpp
        test_aspect_pad_transform.cpp
        test_augmix_transform.cpp
        test_boxes.cpp
        test_clahe_transform.cpp
        test_coarse_dropout_transform.cpp
        test_color_jitter_transform.cpp
        test_darknet_augment.cpp
        test_darknet_letterbox.cpp
        test_darknet_resize.cpp
        test_dataset_partners.cpp
        test_elastic_transform.cpp
        test_fit_transform.cpp
        test_flip.cpp
        test_flip_transform.cpp
        test_full_affine_transform.cpp
        test_gaussian_blur_transform.cpp
        test_gray.cpp
        test_grayscale_transform.cpp
        test_grid_mask_transform.cpp
        test_hsv.cpp
        test_hsv_transform.cpp
        test_image.cpp
        test_in_memory_mask_source.cpp
        test_in_memory_partner_source.cpp
        test_in_memory_sample_source.cpp
        test_label_set.cpp
        test_labels.cpp
        test_letterbox.cpp
        test_magnitude_policy_transform.cpp
        test_min_iou_crop_transform.cpp
        test_mosaic.cpp
        test_mosaic9_transform.cpp
        test_mosaic_transform.cpp
        test_motion_blur_transform.cpp
        test_object_centric_crop_transform.cpp
        test_one_of_pixel_transform.cpp
        test_partner_mixup_transform.cpp
        test_partner_source.cpp
        test_polygon.cpp
        test_random.cpp
        test_random_erasing_transform.cpp
        test_random_resized_crop_transform.cpp
        test_raw_cache.cpp
        test_rectangle.cpp
        test_reference_order.cpp
        test_resize.cpp
        test_rot90_transform.cpp
        test_sample_canvas.cpp
        test_sample_loading.cpp
        test_sensor_noise_transform.cpp
        test_sharpness_transform.cpp
        test_tone_transform.cpp
        test_transform_chain.cpp
        test_vertical_flip_transform.cpp
    DEPENDS
        failure_expectations)
