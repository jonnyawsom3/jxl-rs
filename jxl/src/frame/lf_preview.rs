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
use crate::render::stages::{OutputColorInfo, XybColorConvertStage};
use crate::render::RenderPipelineInPlaceStage;
use crate::util::ShiftRightCeil;

fn scale_rect(rect: Rect, shift: i32) -> Rect {
    if shift >= 0 {
        let factor = 1usize << shift;
        Rect {
            origin: (rect.origin.0 * factor, rect.origin.1 * factor),
            size: (rect.size.0 * factor, rect.size.1 * factor),
        }
    } else {
        let shift = (-shift) as u32;
        let origin = (rect.origin.0 >> shift, rect.origin.1 >> shift);
        let end = (rect.end().0.shrc(shift), rect.end().1.shrc(shift));
        Rect {
            origin,
            size: (end.0 - origin.0, end.1 - origin.1),
        }
    }
}

fn sample_lf_channel(
    image: &Image<f32>,
    x: usize,
    y: usize,
    source_to_output_shift: i32,
) -> f32 {
    let size = image.size();
    if source_to_output_shift > 0 {
        let factor = (1usize << source_to_output_shift) as f64;
        let sx = ((x as f64 + 0.5) / factor - 0.5).clamp(0.0, size.0.saturating_sub(1) as f64);
        let sy = ((y as f64 + 0.5) / factor - 0.5).clamp(0.0, size.1.saturating_sub(1) as f64);
        let x0 = sx.floor() as usize;
        let y0 = sy.floor() as usize;
        let x1 = (x0 + 1).min(size.0 - 1);
        let y1 = (y0 + 1).min(size.1 - 1);
        let dx = (sx - x0 as f64) as f32;
        let dy = (sy - y0 as f64) as f32;
        let row0 = image.row(y0);
        let row1 = image.row(y1);
        let top = row0[x0] * (1.0 - dx) + row0[x1] * dx;
        let bottom = row1[x0] * (1.0 - dx) + row1[x1] * dx;
        top * (1.0 - dy) + bottom * dy
    } else if source_to_output_shift < 0 {
        let factor = 1usize << (-source_to_output_shift) as u32;
        let x0 = x * factor;
        let y0 = y * factor;
        let x1 = (x0 + factor).min(size.0);
        let y1 = (y0 + factor).min(size.1);
        let mut sum = 0.0;
        let mut count = 0usize;
        for sy in y0..y1 {
            for &sample in &image.row(sy)[x0..x1] {
                sum += sample;
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            sum / count as f32
        }
    } else {
        image.row(y)[x]
    }
}

impl Frame {
    #[allow(clippy::too_many_arguments)]
    fn render_lf_frame_rect(
        &self,
        color_type: JxlColorType,
        data_format: JxlDataFormat,
        output_rect: Rect,
        source_to_output_shift: i32,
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
        let len = output_rect.size.0;
        let mut scratch = [
            RowBuffer::new(DataTypeTag::F32, 0, 0, 0, len)?,
            RowBuffer::new(DataTypeTag::F32, 0, 0, 0, len)?,
            RowBuffer::new(DataTypeTag::F32, 0, 0, 0, len)?,
            RowBuffer::new(DataTypeTag::F32, 0, 0, 0, len)?,
        ];

        let mut stage_color_info = output_color_info.clone();
        stage_color_info.tf = output_tf.clone();
        let xyb_stage = XybColorConvertStage::new(0, stage_color_info);

        let mut output_rows = [
            RowBuffer::new(DataTypeTag::F32, 0, 0, 0, len)?,
            RowBuffer::new(DataTypeTag::F32, 0, 0, 0, len)?,
            RowBuffer::new(DataTypeTag::F32, 0, 0, 0, len)?,
        ];

        // At this point, we already verified that lf_frame or lf_frame_data are present.
        let src = if self.header.frame_type == FrameType::RegularFrame {
            self.decoder_state.lf_frames[0].as_ref().unwrap()
        } else {
            self.lf_frame_data.as_ref().unwrap()
        };

        let off = RowBuffer::x0_offset::<f32>();
        for output_y in output_rect.origin.1..output_rect.end().1 {
            for output_x in output_rect.origin.0..output_rect.end().0 {
                let local_x = output_x - output_rect.origin.0;
                for channel in 0..3 {
                    output_rows[channel].get_row_mut::<f32>(output_y)[off + local_x] =
                        sample_lf_channel(
                            &src[channel],
                            output_x,
                            output_y,
                            source_to_output_shift,
                        );
                }
            }

            let [x, y, b] = &mut output_rows;
            let mut rows = [
                &mut x.get_row_mut::<f32>(output_y)[off..off + len],
                &mut y.get_row_mut::<f32>(output_y)[off..off + len],
                &mut b.get_row_mut::<f32>(output_y)[off..off + len],
            ];
            xyb_stage.process_row_chunk((0, 0), len, &mut rows, None, false);

            let input_channels = match color_type {
                JxlColorType::Bgr | JxlColorType::Bgra => {
                    [&output_rows[2], &output_rows[1], &output_rows[0]]
                }
                _ => [&output_rows[0], &output_rows[1], &output_rows[2]],
            };
            save_stage.save_lowmem(
                &input_channels,
                &mut scratch,
                output_buffers,
                output_rect.size,
                output_y,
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
        if self.header.needs_blending() {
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
        let full_size = self.decoder_state.file_header.codestream_image_size();
        let output_shift = self.decoder_state.output_downsampling_shift as usize;
        let target_size = (full_size.0.shrc(output_shift), full_size.1.shrc(output_shift));
        let source_shift = if self.header.frame_type == FrameType::RegularFrame {
            3
        } else {
            3 * self.header.lf_level as usize
        };
        let source_to_output_shift = source_shift as i32 - output_shift as i32;

        let groups = std::mem::take(&mut self.lf_preview_dirty_groups);
        if groups.is_empty() {
            return Ok(false);
        }
        self.decoder_state.lf_frame_was_rendered = true;
        let regions_storage: Vec<Rect> = groups
            .into_iter()
            .map(|g| {
                let rect = self.header.group_rect(g);
                if self.header.frame_type == FrameType::RegularFrame {
                    scale_rect(rect, -3)
                } else {
                    rect
                }
            })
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
            let source_rect = regions[i].clip(if self.header.frame_type == FrameType::RegularFrame {
                self.decoder_state.lf_frames[0].as_ref().unwrap()[0].size()
            } else {
                self.lf_frame_data.as_ref().unwrap()[0].size()
            });
            let output_rect = scale_rect(source_rect, source_to_output_shift).clip(target_size);
            if output_rect.size.0 == 0 || output_rect.size.1 == 0 {
                return Ok(());
            }
            let mut bufs = bufs.get_local_buffers(
                &info,
                output_rect,
                false,
                target_size,
                target_size,
                (0, 0),
            );
            self.render_lf_frame_rect(
                color_type,
                data_format,
                output_rect,
                source_to_output_shift,
                orientation,
                &mut bufs,
                &output_color_info,
                &output_tf,
            )
        })?;

        Ok(!regions.is_empty())
    }
}
