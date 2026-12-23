# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# datasets: the datasets of computer vision.

sushiai_add_module(NAME datasets TIER vision
    SOURCES
        source/augment_pipeline.cpp
        source/compose_recipe.cpp
        source/copy_paste_transform.cpp
        source/geometric_stages.cpp
        source/list_sources.cpp
        source/occlusion_stages.cpp
        source/partner_stages.cpp
        source/policy_stages.cpp
        source/photometric_stages.cpp
        source/preset_recipe.cpp
        source/reference_stages.cpp
        source/stage_params.cpp
        source/transform_table.cpp
        source/batch_inputs.cpp
        source/byte_sink.cpp
        source/binary_collator.cpp
        source/cifar.cpp
        source/classification_collator.cpp
        source/coco_json.cpp
        source/collate_support.cpp
        source/csv.cpp
        source/csv_record.cpp
        source/darknet_pipeline.cpp
        source/decode_file.cpp
        source/detection_collator.cpp
        source/disk.cpp
        source/fit_mask.cpp
        source/fit_pipeline.cpp
        source/fit_sample.cpp
        source/idx.cpp
        source/idx_file.cpp
        source/image_extensions.cpp
        source/image_file.cpp
        source/image_folder.cpp
        source/load_sample_image.cpp
        source/load_sample_mask.cpp
        source/mask_png.cpp
        source/mnist.cpp
        source/multi_label_collator.cpp
        source/pipeline_table.cpp
        source/polygon_mask.cpp
        source/reader_dataset.cpp
        source/reader_section.cpp
        source/reader_table.cpp
        source/regression_collator.cpp
        source/sample_cache.cpp
        source/section_count.cpp
        source/segmentation_collator.cpp
        source/weighted_collator.cpp
        source/split_audit.cpp
        source/stored_pixels.cpp
        source/sample_weights.cpp
        source/table_dataset.cpp
        source/task_dataset.cpp
        source/task_table.cpp
        source/voc_xml.cpp
        source/xml_element.cpp
        source/yolo_txt.cpp
    PUBLIC_DEPENDS config data failure shape vision/codecs vision/imaging
    PRIVATE_DEPENDS dtype hash seam vision/segment
    EXTERNAL_PUBLIC SushiRuntime::core
    EXTERNAL_PRIVATE_LINKS SushiLog::text)
