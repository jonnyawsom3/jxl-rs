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
use crate::headers::frame_header::FrameType;
use crate::headers::{CustomTransformData, Orientation};
use crate::image::{DataTypeTag, Image, Rect};
use crate::render::buffer_splitter::{BufferSplitter, OutputChannelRef, SaveStageBufferInfo};
use crate::render::low_memory_pipeline::row_buffers::RowBuffer;
use crate::render::save::SaveStage;
use crate::render::stages::{OutputColorInfo, Upsample8x, XybColorConvertStage};
use crate::render::{Channels, ChannelsMut, RenderPipelineInOutStage, RenderPipelineInPlaceStage};
use crate::util::mirror;

/// Upsample a rectangular region by one 8x level, retaining XYB values.
///
/// `src_origin` is allowed to be negative or extend past the source image. Such
/// samples are mirrored at the image boundary. The caller can therefore request
/// a one-pixel border around a region before another 8x stage consumes it.
fn upsample_lf_region(
    src: &[Image<f32>; 3],
    src_origin: (isize, isize),
    src_size: (usize, usize),
    factors: &CustomTransformData,
) -> Result<[Image<f32>; 3]> {
    const LF_ROW_OFFSET: usize = 8;

    let output_size = (src_size.0 * 8, src_size.1 * 8);
    let mut output = [
        Image::new(output_size)?,
        Image::new(output_size)?,
        Image::new(output_size)?,
    ];
    let upsample_stage = Upsample8x::new(factors, 0);
    let x0_off = RowBuffer::x0_offset::<f32>();

    for c in 0..3 {
        let src_channel = &src[c];
        let (src_width, src_height) = src_channel.size();
        let mut input_rows = RowBuffer::new(DataTypeTag::F32, 2, 0, 0, src_size.0)?;
        let mut output_rows = RowBuffer::new(DataTypeTag::F32, 0, 3, 3, output_size.0)?;

        // Include the two input rows required above and below the region.
        for yy in -2..(src_size.1 as isize + 2) {
            let sy = mirror(src_origin.1 + yy, src_height);
            let src_row = src_channel.row(sy);
            let row_y = (yy + LF_ROW_OFFSET as isize) as usize;
            let row = input_rows.get_row_mut::<f32>(row_y);

            // Include two horizontal border samples on either side. This also
            // handles regions touching an image edge through mirror().
            for ix in 0..(src_size.0 + 4) {
                let sx = mirror(src_origin.0 + ix as isize - 2, src_width);
                row[x0_off - 2 + ix] = src_row[sx];
            }

            if yy < 2 {
                continue;
            }

            let y = (yy - 2) as usize;
            let input_ref = &input_rows;
            let input_channels = Channels::from_row_buffers(
                std::slice::from_ref(&input_ref),
                x0_off,
                y + LF_ROW_OFFSET,
                src_size.1 + LF_ROW_OFFSET + 2,
                2,
            );
            {
                let mut output_channels = ChannelsMut::from_row_buffers(
                    std::slice::from_mut(&mut output_rows),
                    x0_off,
                    y * 8,
                    8,
                );

                upsample_stage.process_row_chunk(
                    (0, 0),
                    src_size.0,
                    &input_channels,
                    &mut output_channels,
                    None,
                    false,
                );
            }

            for dy in 0..8 {
                let output_y = y * 8 + dy;
                let src_row = output_rows.get_row::<f32>(output_y);
                output[c].row_mut(output_y)[..output_size.0]
                    .copy_from_slice(&src_row[x0_off..x0_off + output_size.0]);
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
        rect: Rect,
        upsampled_rect: Rect,
        upsample_stages: usize,
        orientation: Orientation,
        output_buffers: &mut [Option<OutputChannelRef>],
        output_color_info: &OutputColorInfo,
        output_tf: &TransferFunction,
    ) -> Result<()> {
        // LFFrame level N is stored at 1:(8^N). Reconstruct all preceding LF
        // levels here so the preview covers the full output image. Keep one
        // source pixel of padding around every intermediate region; after an
        // 8x stage this gives the next stage eight pixels of filter support.
        let original_src = if self.header.frame_type == FrameType::RegularFrame {
            self.decoder_state.lf_frames[0].as_ref().unwrap()
        } else {
            self.lf_frame_data.as_ref().unwrap()
        };

        let mut intermediate: Option<[Image<f32>; 3]> = None;
        let mut stage_rect = rect;

        for _ in 1..upsample_stages {
            let source = intermediate.as_ref().unwrap_or(original_src);
            let padded_origin = (
                stage_rect.origin.0 as isize - 1,
                stage_rect.origin.1 as isize - 1,
            );
            let padded_size = (stage_rect.size.0 + 2, stage_rect.size.1 + 2);

            intermediate = Some(upsample_lf_region(
                source,
                padded_origin,
                padded_size,
                &self.decoder_state.file_header.transform_data,
            )?);

            // The requested region begins one source pixel (eight output
            // pixels) inside the padded intermediate image.
            stage_rect = Rect {
                origin: (8, 8),
                size: (stage_rect.size.0 * 8, stage_rect.size.1 * 8),
            };
        }

        let src = intermediate.as_ref().unwrap_or(original_src);
        let rect = stage_rect;

        // The final 8x stage is streamed to the output to avoid allocating a
        // full-resolution temporary image.
        let save_stage = SaveStage::new(
            &[0, 1, 2],
            orientation,
            0,
            color_type,
            data_format,
            color_type.has_alpha(),
            None,
        );
        let len = rect.size.0;
        let ulen = len * 8;
        let mut scratch = [
            RowBuffer::new(DataTypeTag::F32, 0, 0, 0, ulen)?,
            RowBuffer::new(DataTypeTag::F32, 0, 0, 0, ulen)?,
            RowBuffer::new(DataTypeTag::F32, 0, 0, 0, ulen)?,
            RowBuffer::new(DataTypeTag::F32, 0, 0, 0, ulen)?,
        ];

        let upsample_stage = Upsample8x::new(&self.decoder_state.file_header.transform_data, 0);

        let mut stage_color_info = output_color_info.clone();
        stage_color_info.tf = output_tf.clone();
        let xyb_stage = XybColorConvertStage::new(0, stage_color_info);

        let mut lf_rows = [
            RowBuffer::new(DataTypeTag::F32, 2, 0, 0, len)?,
            RowBuffer::new(DataTypeTag::F32, 2, 0, 0, len)?,
            RowBuffer::new(DataTypeTag::F32, 2, 0, 0, len)?,
        ];

        // Converted to RGB in place.
        let mut upsampled_rows = [
            RowBuffer::new(DataTypeTag::F32, 0, 3, 3, ulen)?,
            RowBuffer::new(DataTypeTag::F32, 0, 3, 3, ulen)?,
            RowBuffer::new(DataTypeTag::F32, 0, 3, 3, ulen)?,
        ];

        const LF_ROW_OFFSET: usize = 8;
        let x0 = rect.origin.0;
        let x1 = rect.end().0;
        let lf_size = src[0].size();
        let x0_off = RowBuffer::x0_offset::<f32>();

        // Work in coordinates local to this region. SaveStage receives rows
        // relative to upsampled_rect.origin, while the region origin itself is
        // supplied separately.
        for yy in -2..(rect.size.1 as isize + 2) {
            let sy = mirror(rect.origin.1 as isize + yy, lf_size.1);

            // Fill in input.
            for c in 0..3 {
                let bufy = (yy + LF_ROW_OFFSET as isize) as usize;
                let row = lf_rows[c].get_row_mut::<f32>(bufy);
                let srow = src[c].row(sy);
                row[x0_off..x0_off + len].copy_from_slice(&srow[x0..x1]);
                row[x0_off - 1] = srow[mirror(x0 as isize - 1, lf_size.0)];
                row[x0_off - 2] = srow[mirror(x0 as isize - 2, lf_size.0)];
                row[x0_off + len] = srow[mirror(x1 as isize, lf_size.0)];
                row[x0_off + len + 1] = srow[mirror(x1 as isize + 1, lf_size.0)];
            }

            if yy < 2 {
                continue;
            }

            let y = (yy - 2) as usize;

            // Upsample.
            for c in 0..3 {
                let lf_row_ref = &lf_rows[c];
                let input_channels = Channels::from_row_buffers(
                    std::slice::from_ref(&lf_row_ref),
                    x0_off,
                    y + LF_ROW_OFFSET,
                    rect.size.1 + LF_ROW_OFFSET + 2,
                    2,
                );
                let mut output_channels = ChannelsMut::from_row_buffers(
                    std::slice::from_mut(&mut upsampled_rows[c]),
                    x0_off,
                    y * 8,
                    8,
                );

                upsample_stage.process_row_chunk(
                    (0, 0),
                    len,
                    &input_channels,
                    &mut output_channels,
                    None,
                    false,
                );
            }

            // Convert XYB and save the eight output rows.
            for uy in y * 8..y * 8 + 8 {
                let [x, y_channel, b] = &mut upsampled_rows;
                let mut rows = [
                    &mut x.get_row_mut::<f32>(uy)[x0_off..],
                    &mut y_channel.get_row_mut::<f32>(uy)[x0_off..],
                    &mut b.get_row_mut::<f32>(uy)[x0_off..],
                ];
                xyb_stage.process_row_chunk((0, 0), ulen, &mut rows, None, false);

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
                    upsampled_rect.size,
                    uy,
                    upsampled_rect.origin,
                    self.decoder_state.output_viewport,
                    (0, 0),
                )?;
            }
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
            // We only render color data, and only to 3- or 4-channel output buffers.
            return Ok(false);
        }
        let (xsize, ysize) = self.decoder_state.file_header.codestream_image_size();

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

        let upsample_stages = if self.header.frame_type == FrameType::LFFrame {
            self.header.lf_level as usize
        } else {
            1
        };
        let upsample_factor = 1usize << (3 * upsample_stages);

        parallel_runner.run_ordered(regions.len(), None, &|i| {
            let r = &regions[i];
            let upsampled_rect = Rect {
                size: (r.size.0 * upsample_factor, r.size.1 * upsample_factor),
                origin: (r.origin.0 * upsample_factor, r.origin.1 * upsample_factor),
            };
            let upsampled_rect = upsampled_rect.clip((xsize, ysize));
            let mut bufs = bufs.get_local_buffers(
                &info,
                upsampled_rect,
                false,
                (xsize, ysize),
                (xsize, ysize),
                (0, 0),
            );
            self.render_lf_frame_rect(
                color_type,
                data_format,
                *r,
                upsampled_rect,
                upsample_stages,
                orientation,
                &mut bufs,
                &output_color_info,
                &output_tf,
            )
        })?;

        Ok(!regions.is_empty())
    }
}
