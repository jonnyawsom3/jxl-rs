// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use crate::api::{
    JxlColorProfile, JxlColorType, JxlDataFormat, JxlOutputBuffer, JxlParallelRunner,
    JxlPixelFormat,
};
use crate::color::tf::TransferFunction;
use crate::error::Result;
use crate::frame::Frame;
use crate::headers::Orientation;
use crate::headers::frame_header::FrameType;
use crate::image::{DataTypeTag, Image, Rect};
use crate::render::buffer_splitter::{BufferSplitter, OutputChannelRef, SaveStageBufferInfo};
use crate::render::low_memory_pipeline::row_buffers::RowBuffer;
use crate::render::save::SaveStage;
use crate::render::stages::{OutputColorInfo, Upsample8x, XybColorConvertStage};
use crate::render::{Channels, ChannelsMut, RenderPipelineInOutStage, RenderPipelineInPlaceStage};
use crate::util::mirror;

fn upsample_lf_patch(
    src: &[Image<f32>; 3],
    src_origin: (usize, usize),
    src_full_size: (usize, usize),
    core_rect: Rect,
    output_rect: Rect,
    upsample_stage: &Upsample8x,
) -> Result<[Image<f32>; 3]> {
    let width = core_rect.size.0;
    let height = core_rect.size.1;
    let output_width = width * 8;
    let output_height = height * 8;
    debug_assert_eq!(output_rect.origin, (core_rect.origin.0 * 8, core_rect.origin.1 * 8));
    debug_assert_eq!(output_rect.size, (output_width, output_height));

    let mut output = [
        Image::new((output_width, output_height))?,
        Image::new((output_width, output_height))?,
        Image::new((output_width, output_height))?,
    ];
    let mut input_rows = [
        RowBuffer::new(DataTypeTag::F32, 2, 0, 0, width)?,
        RowBuffer::new(DataTypeTag::F32, 2, 0, 0, width)?,
        RowBuffer::new(DataTypeTag::F32, 2, 0, 0, width)?,
    ];
    let mut output_rows = [
        RowBuffer::new(DataTypeTag::F32, 0, 3, 3, output_width)?,
        RowBuffer::new(DataTypeTag::F32, 0, 3, 3, output_width)?,
        RowBuffer::new(DataTypeTag::F32, 0, 3, 3, output_width)?,
    ];
    let off = RowBuffer::x0_offset::<f32>();

    for y in 0..height {
        let global_y = core_rect.origin.1 + y;
        for c in 0..3 {
            for dy in -2isize..=2 {
                let gy = mirror(global_y as isize + dy, src_full_size.1);
                let local_y = gy - src_origin.1;
                let src_row = src[c].row(local_y);
                let row = input_rows[c].get_row_mut::<f32>((global_y as isize + dy + 8) as usize);
                for dx in -2isize..(width as isize + 2) {
                    let gx = mirror(core_rect.origin.0 as isize + dx, src_full_size.0);
                    let local_x = gx - src_origin.0;
                    row[(off as isize + dx) as usize] = src_row[local_x];
                }
            }

            let input_row_ref = &input_rows[c];
            let input_channels = Channels::from_row_buffers(
                std::slice::from_ref(&input_row_ref),
                off,
                global_y + 8,
                src_full_size.1 + 10,
                2,
            );
            {
                let mut output_channels = ChannelsMut::from_row_buffers(
                    std::slice::from_mut(&mut output_rows[c]),
                    off,
                    y * 8,
                    8,
                );
                upsample_stage.process_row_chunk(
                    (0, 0),
                    width,
                    &input_channels,
                    &mut output_channels,
                    None,
                    false,
                );
            }

            for dy in 0..8 {
                let row = output_rows[c].get_row::<f32>(y * 8 + dy);
                output[c].row_mut(y * 8 + dy).copy_from_slice(&row[off..off + output_width]);
            }
        }
    }

    Ok(output)
}

impl Frame {
    #[allow(clippy::too_many_arguments)]
    fn render_lf_frame_rect(
        &self,
        color_type: JxlColorType,
        data_format: JxlDataFormat,
        output_rect: Rect,
        lf_level: usize,
        orientation: Orientation,
        output_buffers: &mut [Option<OutputChannelRef>],
        output_color_info: &OutputColorInfo,
        output_tf: &TransferFunction,
    ) -> Result<()> {
        let save_stage = SaveStage::new(
            &[0, 1, 2],
            orientation,
            0,
            color_type,
            data_format,
            color_type.has_alpha(),
            None,
        );
        let canvas = self.decoder_state.output_viewport;
        let width = output_rect.size.0;
        let mut scratch = [
            RowBuffer::new(DataTypeTag::F32, 0, 0, 0, width)?,
            RowBuffer::new(DataTypeTag::F32, 0, 0, 0, width)?,
            RowBuffer::new(DataTypeTag::F32, 0, 0, 0, width)?,
            RowBuffer::new(DataTypeTag::F32, 0, 0, 0, width)?,
        ];
        let mut upsampled_rows = [
            RowBuffer::new(DataTypeTag::F32, 0, 3, 3, width)?,
            RowBuffer::new(DataTypeTag::F32, 0, 3, 3, width)?,
            RowBuffer::new(DataTypeTag::F32, 0, 3, 3, width)?,
        ];

        let upsample_stage = Upsample8x::new(&self.decoder_state.file_header.transform_data, 0);
        let mut stage_color_info = output_color_info.clone();
        stage_color_info.tf = output_tf.clone();
        let xyb_stage = XybColorConvertStage::new(0, stage_color_info);

        // At this point, we already verified that lf_frame or lf_frame_data are present.
        let src = if self.header.frame_type == FrameType::RegularFrame {
            self.decoder_state.lf_frames[0].as_ref().unwrap()
        } else {
            self.lf_frame_data.as_ref().unwrap()
        };

        let mut stage_sizes = Vec::with_capacity(lf_level + 1);
        stage_sizes.push(src[0].size());
        for _ in 0..lf_level {
            let size = *stage_sizes.last().unwrap();
            stage_sizes.push((size.0 * 8, size.1 * 8));
        }

        // Each stage needs two source samples of halo around the input samples it uses.
        // Plan the required rectangles backwards so only the requested output tile is built.
        let mut wanted = output_rect;
        let mut stages = Vec::with_capacity(lf_level);
        for stage in (0..lf_level).rev() {
            let full_size = stage_sizes[stage];
            let end = wanted.end();
            let core_origin = (wanted.origin.0 / 8, wanted.origin.1 / 8);
            let core_end = (end.0.div_ceil(8), end.1.div_ceil(8));
            let core_rect = Rect {
                origin: core_origin,
                size: (
                    core_end.0.saturating_sub(core_origin.0),
                    core_end.1.saturating_sub(core_origin.1),
                ),
            };
            let stage_output_rect = Rect {
                origin: (core_origin.0 * 8, core_origin.1 * 8),
                size: (core_rect.size.0 * 8, core_rect.size.1 * 8),
            };
            let input_origin = (
                core_origin.0.saturating_sub(2),
                core_origin.1.saturating_sub(2),
            );
            let input_end = (
                core_rect.end().0.saturating_add(2).min(full_size.0),
                core_rect.end().1.saturating_add(2).min(full_size.1),
            );
            wanted = Rect {
                origin: input_origin,
                size: (
                    input_end.0.saturating_sub(input_origin.0),
                    input_end.1.saturating_sub(input_origin.1),
                ),
            };
            stages.push((full_size, core_rect, stage_output_rect));
        }
        stages.reverse();

        let mut current = [
            Image::new(wanted.size)?,
            Image::new(wanted.size)?,
            Image::new(wanted.size)?,
        ];
        for c in 0..3 {
            for y in 0..wanted.size.1 {
                let src_row = src[c].row(wanted.origin.1 + y);
                current[c]
                    .row_mut(y)
                    .copy_from_slice(&src_row[wanted.origin.0..wanted.end().0]);
            }
        }

        let mut current_origin = wanted.origin;
        for (full_size, core_rect, stage_output_rect) in stages {
            current = upsample_lf_patch(
                &current,
                current_origin,
                full_size,
                core_rect,
                stage_output_rect,
                &upsample_stage,
            )?;
            current_origin = stage_output_rect.origin;
        }

        let local_origin = (
            output_rect.origin.0 - current_origin.0,
            output_rect.origin.1 - current_origin.1,
        );
        let off = RowBuffer::x0_offset::<f32>();
        for y in 0..output_rect.size.1 {
            let frame_y = output_rect.origin.1 + y;
            let source_y = local_origin.1 + y;
            for c in 0..3 {
                let row = upsampled_rows[c].get_row_mut::<f32>(frame_y);
                row[off..off + width].copy_from_slice(
                    &current[c].row(source_y)[local_origin.0..local_origin.0 + width],
                );
            }

            // Convert XYB to RGB in place.
            let [x, y, b] = &mut upsampled_rows;
            let mut rows = [
                &mut x.get_row_mut::<f32>(frame_y)[off..],
                &mut y.get_row_mut::<f32>(frame_y)[off..],
                &mut b.get_row_mut::<f32>(frame_y)[off..],
            ];
            xyb_stage.process_row_chunk((0, 0), width, &mut rows, None, false);

            let input_channels = match color_type {
                JxlColorType::Bgr | JxlColorType::Bgra => {
                    [&upsampled_rows[2], &upsampled_rows[1], &upsampled_rows[0]]
                }
                _ => [&upsampled_rows[0], &upsampled_rows[1], &upsampled_rows[2]],
            };
            save_stage.save_lowmem(
                &input_channels,
                &mut scratch,
                output_buffers,
                output_rect.size,
                frame_y,
                output_rect.origin,
                canvas,
                (0, 0),
            )?;
        }

        Ok(())
    }

    pub fn maybe_preview_lf_frame(
        &mut self,
        pixel_format: &JxlPixelFormat,
        output_buffers: &mut [JxlOutputBuffer<'_>],
        output_profile: &JxlColorProfile,
        parallel_runner: &mut dyn JxlParallelRunner,
    ) -> Result<bool> {
        if self.decoder_state.output_downsampling_shift != 0 || self.header.needs_blending() {
            return Ok(false);
        }
        if !((self.header.has_lf_frame() && self.header.frame_type == FrameType::RegularFrame)
            || (self.header.frame_type == FrameType::LFFrame && self.header.lf_level > 0))
        {
            return Ok(false);
        }

        let output_color_info = OutputColorInfo::from_header(&self.decoder_state.file_header)?;

        let Some(output_tf) = output_profile.transfer_function().map(|tf| {
            TransferFunction::from_api_tf(
                tf,
                output_color_info.intensity_target,
                output_color_info.luminances,
            )
        }) else {
            return Ok(false);
        };

        let image_metadata = &self.decoder_state.file_header.image_metadata;
        if !image_metadata.xyb_encoded || !image_metadata.extra_channel_info.is_empty() {
            // We only render LF frames for XYB VarDCT images with no extra channels.
            // TODO(veluca): we might want to relax this to "no alpha".
            return Ok(false);
        }
        let color_type = pixel_format.color_type;
        let Some(data_format) = pixel_format.color_data_format else {
            return Ok(false);
        };
        if output_buffers.is_empty()
            || !matches!(
                color_type,
                JxlColorType::Rgb | JxlColorType::Rgba | JxlColorType::Bgr | JxlColorType::Bgra,
            )
        {
            // We only render color data, and only to 3- or 4- channel output buffers.
            return Ok(false);
        }
        let (xsize, ysize) = self.decoder_state.file_header.codestream_image_size();
        let lf_level = if self.header.frame_type == FrameType::RegularFrame {
            1
        } else {
            self.header.lf_level as usize
        };
        let scale = 1usize << (3 * lf_level);

        let groups = std::mem::take(&mut self.lf_preview_dirty_groups);
        if groups.is_empty() {
            return Ok(false);
        }
        self.decoder_state.lf_frame_was_rendered = true;
        let regions_storage: Vec<Rect> = groups
            .into_iter()
            .map(|g| self.header.group_rect(g))
            .collect();
        let regions = &regions_storage[..];

        let orientation = if self.decoder_state.adjust_orientation {
            image_metadata.orientation
        } else {
            Orientation::Identity
        };
        let info = SaveStageBufferInfo {
            downsample: (0, 0),
            orientation,
            byte_size: data_format.bytes_per_pixel(color_type),
            after_extend: false,
            output_viewport: Some(self.decoder_state.output_viewport),
        };
        let info = [Some(info)];
        let mut bufs = [Some(JxlOutputBuffer::reborrow(&mut output_buffers[0]))];
        let bufs = BufferSplitter::new(&mut bufs);
        parallel_runner.run_ordered(regions.len(), None, &|i| {
            let r = &regions[i];
            let output_rect = Rect {
                size: (r.size.0 * scale, r.size.1 * scale),
                origin: (r.origin.0 * scale, r.origin.1 * scale),
            }
            .clip((xsize, ysize));
            if output_rect.size.0 == 0 || output_rect.size.1 == 0 {
                return Ok(());
            }
            let mut bufs = bufs.get_local_buffers(
                &info,
                output_rect,
                false,
                (xsize, ysize),
                (xsize, ysize),
                (0, 0),
            );
            self.render_lf_frame_rect(
                color_type,
                data_format,
                output_rect,
                lf_level,
                orientation,
                &mut bufs,
                &output_color_info,
                &output_tf,
            )
        })?;

        Ok(!regions.is_empty())
    }
}
