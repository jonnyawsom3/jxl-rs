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
use crate::headers::frame_header::{Encoding, FrameType};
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

fn logical_size(physical_size: usize, _group_dim: usize, channel_shift: usize) -> usize {
    physical_size.shrc(channel_shift)
}

fn logical_to_storage(index: usize, group_dim: usize, channel_shift: usize) -> usize {
    if group_dim == 0 {
        return index;
    }
    let logical_group_dim = (group_dim >> channel_shift).max(1);
    (index / logical_group_dim) * group_dim + (index % logical_group_dim)
}

#[inline]
fn for_axis_samples(
    output_coord: usize,
    source_to_output_shift: i32,
    source_size: usize,
    mut f: impl FnMut(usize, f32),
) {
    if source_size == 0 {
        return;
    }
    if source_to_output_shift > 0 {
        let factor = (1usize << source_to_output_shift) as f64;
        let source_pos = ((output_coord as f64 + 0.5) / factor - 0.5)
            .clamp(0.0, source_size.saturating_sub(1) as f64);
        let lo = source_pos.floor() as usize;
        let hi = (lo + 1).min(source_size - 1);
        let frac = (source_pos - lo as f64) as f32;
        f(lo, 1.0 - frac);
        if hi != lo {
            f(hi, frac);
        }
    } else if source_to_output_shift < 0 {
        let factor = 1usize << (-source_to_output_shift) as u32;
        let start = output_coord.saturating_mul(factor).min(source_size - 1);
        let end = start.saturating_add(factor).min(source_size);
        let weight = 1.0 / (end - start) as f32;
        for coord in start..end {
            f(coord, weight);
        }
    } else {
        f(output_coord.min(source_size - 1), 1.0);
    }
}

#[inline]
fn sample_lf_channel(
    image: &Image<f32>,
    x: usize,
    y: usize,
    source_to_output_shift_x: i32,
    source_to_output_shift_y: i32,
    group_dim: usize,
    hshift: usize,
    vshift: usize,
) -> f32 {
    let physical_size = image.size();
    let logical_width = logical_size(physical_size.0, group_dim, hshift);
    let logical_height = logical_size(physical_size.1, group_dim, vshift);
    let mut sum = 0.0;
    for_axis_samples(y, source_to_output_shift_y, logical_height, |sy, wy| {
        let storage_y = logical_to_storage(sy, group_dim, vshift).min(physical_size.1 - 1);
        let row = image.row(storage_y);
        for_axis_samples(x, source_to_output_shift_x, logical_width, |sx, wx| {
            let storage_x = logical_to_storage(sx, group_dim, hshift).min(physical_size.0 - 1);
            sum += row[storage_x] * wx * wy;
        });
    });
    sum
}

impl Frame {
    fn select_lf_frame_source(
        &self,
        first_slot: usize,
        output_shift: usize,
    ) -> Option<(&[Image<f32>; 3], usize, usize, [usize; 3], [usize; 3])> {
        let mut slot = first_slot;
        let mut selected = None;
        while slot < self.decoder_state.lf_frames.len() {
            if let Some(img) = self.decoder_state.lf_frames[slot].as_ref() {
                let stored_shift = self.decoder_state.lf_frame_source_shifts[slot] as usize;
                if stored_shift <= output_shift {
                    selected = Some((
                        img,
                        stored_shift,
                        self.decoder_state.lf_frame_group_dim[slot],
                        self.decoder_state.lf_frame_hshift[slot].map(usize::from),
                        self.decoder_state.lf_frame_vshift[slot].map(usize::from),
                    ));
                } else {
                    break;
                }
            }
            if !self.decoder_state.lf_frame_uses_next_level[slot] {
                break;
            }
            slot += 1;
        }
        selected
    }

    #[allow(clippy::too_many_arguments)]
    fn render_lf_frame_rect(
        &self,
        color_type: JxlColorType,
        data_format: JxlDataFormat,
        src: &[Image<f32>; 3],
        output_rect: Rect,
        source_shift: usize,
        output_shift: usize,
        group_dim: usize,
        hshift: [usize; 3],
        vshift: [usize; 3],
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
                            source_shift as i32 + hshift[channel] as i32
                                - output_shift as i32,
                            source_shift as i32 + vshift[channel] as i32
                                - output_shift as i32,
                            group_dim,
                            hshift[channel],
                            vshift[channel],
                        );
                }
            }

            let [x, y, b] = &mut output_rows;
            // Keep the padded tail of each RowBuffer available to the SIMD stage.
            // It processes ceil(len / vector_width) full vectors, so limiting these
            // slices to `len` would silently skip the final partial vector (and can
            // skip the entire row for narrow 1:64 output groups).
            let mut rows = [
                &mut x.get_row_mut::<f32>(output_y)[off..],
                &mut y.get_row_mut::<f32>(output_y)[off..],
                &mut b.get_row_mut::<f32>(output_y)[off..],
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
        if self.header.needs_blending()
            || self.header.needs_extend(
                self.decoder_state.file_header.codestream_image_size(),
            )
            || self.header.can_be_referenced
            || self.header.has_patches()
            || self.header.has_splines()
            || self.header.has_noise()
            || self.header.num_extra_channels != 0
            || self.header.upsampling != 1
        {
            return Ok(false);
        }
        if self.header.frame_type != FrameType::RegularFrame
            && !(self.header.frame_type == FrameType::LFFrame && self.header.lf_level > 0)
        {
            return Ok(false);
        }

        let image_metadata = &self.decoder_state.file_header.image_metadata;
        if !image_metadata.xyb_encoded || !image_metadata.extra_channel_info.is_empty() {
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

        let full_size = self.decoder_state.file_header.codestream_image_size();
        let output_shift = self.decoder_state.output_downsampling_shift as usize;
        let target_size = (full_size.0.shrc(output_shift), full_size.1.shrc(output_shift));
        let frame_shift = 3 * self.header.lf_level as usize;
        let own_lf_shift = frame_shift + 3;
        let has_vardct_lf = self.header.encoding == Encoding::VarDCT;
        let use_native_lf = has_vardct_lf && output_shift >= own_lf_shift;
        let next_lf_shift = if has_vardct_lf {
            own_lf_shift
        } else {
            frame_shift + 3
        };

        let mut source_is_lf_image = false;
        let mut source_uses_next_lf_frame = false;
        let source: Option<(
            &[Image<f32>; 3],
            usize,
            usize,
            [usize; 3],
            [usize; 3],
        )>;

        if self.header.frame_type == FrameType::RegularFrame {
            let next_source = if self.header.has_lf_frame() {
                self.select_lf_frame_source(self.header.lf_level as usize, output_shift)
            } else {
                None
            };
            if let Some(next_source) = next_source {
                source = Some(next_source);
                source_uses_next_lf_frame = true;
            } else if use_native_lf {
                // Every VarDCT frame has its own 1:8 LF image. Use it whenever a
                // secondary LF frame is absent or only available at a coarser grid.
                source_is_lf_image = true;
                source = self.lf_image.as_ref().map(|img| {
                    (
                        img,
                        own_lf_shift,
                        self.header.group_dim(),
                        std::array::from_fn(|c| self.header.hshift(c)),
                        std::array::from_fn(|c| self.header.vshift(c)),
                    )
                });
            } else {
                return Ok(false);
            }
        } else if self.header.frame_type == FrameType::LFFrame {
            let next_source = if self.header.has_lf_frame() && output_shift >= next_lf_shift {
                self.select_lf_frame_source(self.header.lf_level as usize, output_shift)
            } else {
                None
            };
            if let Some(next_source) = next_source {
                // Prefer the deeper LF frame only when its native grid is fine enough
                // for this request. Otherwise continue with this frame's own data.
                source = Some(next_source);
                source_uses_next_lf_frame = true;
            } else if use_native_lf {
                // A VarDCT LF frame always has its own 1:8 LF image. It is the native
                // output for this frame when no usable deeper LF frame exists.
                source_is_lf_image = true;
                source = self.lf_image.as_ref().map(|img| {
                    (
                        img,
                        own_lf_shift,
                        self.header.group_dim(),
                        std::array::from_fn(|c| self.header.hshift(c)),
                        std::array::from_fn(|c| self.header.vshift(c)),
                    )
                });
            } else {
                // Modular LF frames have no separate VarDCT LF image. VarDCT frames
                // also use this path when HF passes are required. The stored shift
                // records any direct output downsampling already applied by the pipeline.
                source = self.lf_frame_data.as_ref().map(|img| {
                    (img, self.lf_frame_data_source_shift, 0, [0; 3], [0; 3])
                });
            }
        } else {
            return Ok(false);
        }

        let Some((src, source_shift, group_dim, hshift, vshift)) = source else {
            return Ok(false);
        };
        // Never enlarge a lower-resolution LF source to satisfy a finer output request.
        // Wait for a frame whose native grid is at least as detailed as the requested grid.
        if source_shift > output_shift {
            return Ok(false);
        }

        // Keep dirty groups in the frame while the selected source borrows `self`.
        // They are cleared only after the preview render has completed successfully.
        let groups: Vec<_> = self.lf_preview_dirty_groups.iter().copied().collect();
        if groups.is_empty() {
            return Ok(false);
        }
        let region_shift = frame_shift as i32 - output_shift as i32;
        let regions_storage: Vec<Rect> = groups
            .iter()
            .copied()
            .map(|g| scale_rect(self.header.group_rect(g), region_shift).clip(target_size))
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
            let output_rect = regions[i];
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
                src,
                output_rect,
                source_shift,
                output_shift,
                group_dim,
                hshift,
                vshift,
                orientation,
                &mut bufs,
                &output_color_info,
                &output_tf,
            )
        })?;

        // `src` may borrow an LF image from `self`; defer mutating the dirty set until
        // after the render closure has finished using that borrow.
        for group in groups {
            self.lf_preview_dirty_groups.remove(&group);
        }

        let rendered = regions.iter().any(|r| r.size.0 != 0 && r.size.1 != 0);
        let max_needed_passes = self.max_needed_passes();
        let required_pass_groups_complete = (0..max_needed_passes).all(|pass| {
            self.group_status.remaining_groups_per_pass[pass] == 0
        });
        // A VarDCT LF image is complete once its LF groups are finalized when no HF
        // pass is needed. A modular LF frame, however, stores its image in the modular
        // channel/squeeze graph itself, so all output groups must be complete even when
        // no later modular pass is required.
        let image_groups_complete = (self.header.encoding == Encoding::VarDCT
            && max_needed_passes == 0)
            || self.group_status.incomplete_groups == 0;
        let required_passes_complete =
            required_pass_groups_complete && image_groups_complete;
        self.decoder_state.lf_preview_is_final =
            rendered && source_shift <= output_shift && required_passes_complete;
        self.decoder_state.lf_frame_was_rendered = self.decoder_state.lf_preview_is_final;
        self.lf_preview_replaces_vardct = rendered
            && self.header.encoding == Encoding::VarDCT
            && self.downsampling_shift_for_current_frame() >= 3;
        self.lf_preview_source_is_lf_image = source_is_lf_image;
        self.lf_preview_source_uses_next_lf_frame = source_uses_next_lf_frame;
        Ok(rendered)
    }
}
