// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use std::collections::{BTreeSet, HashSet};

use adaptive_lf_smoothing::adaptive_lf_smoothing;
use block_context_map::BlockContextMap;
use color_correlation_map::ColorCorrelationParams;
use modular::{FullModularImage, ModularStorage, Tree};
use quant_weights::DequantMatrices;
use quantizer::{LfQuantFactors, QuantizerParams};

use crate::api::{AlphaMode, JxlDecoderOptions, JxlParallelRunner, JxlProgressiveStatus};
use crate::entropy_coding::decode::Histograms;
use crate::error::Result;
use crate::features::epf::SigmaSource;
use crate::features::noise::Noise;
use crate::features::patches::PatchesDictionary;
use crate::features::spline::Splines;
use crate::headers::FileHeader;
use crate::headers::extra_channels::ExtraChannelInfo;
use crate::headers::frame_header::{Encoding, FrameHeader, FrameType};
use crate::headers::permutation::Permutation;
use crate::headers::toc::Toc;
use crate::image::{BufferRecycler, Image, Rect};
use crate::render::buffer_splitter::{OutputChannelRef, OutputChannelSplitter};
use crate::util::sync::{Arc, Mutex};
use crate::util::tracing_wrappers::*;

mod adaptive_lf_smoothing;
mod block_context_map;
mod coeff_order;
pub mod color_correlation_map;
pub mod decode;
mod group;
pub mod lf_preview;
pub mod modular;
mod quant_weights;
pub mod quantizer;
pub mod render;

pub(crate) use group::VarDctBuffers;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Section {
    LfGlobal,
    Lf { group: usize },
    HfGlobal,
    Hf { group: usize, pass: usize },
}

#[derive(Debug)]
pub struct LfGlobalState {
    lf_quant: LfQuantFactors,
    pub quant_params: Option<QuantizerParams>,
    block_context_map: Option<BlockContextMap>,
    color_correlation_params: Option<ColorCorrelationParams>,
    tree: Option<Tree>,
    modular_global: FullModularImage,
    total_bits_read: usize,
}

pub struct PassState {
    coeff_orders: Vec<Permutation>,
    histograms: Histograms,
}

use crate::util::{CacheLine, SharedSnapshot};

pub struct HfGlobalState {
    num_histograms: u32,
    passes: Vec<PassState>,
    dequant_matrices: DequantMatrices,
    hf_coefficients: Vec<Mutex<Vec<CacheLine>>>,
    use_i16: bool,
}

#[derive(Debug)]
pub struct ReferenceFrame {
    pub frame: Vec<Image<f32>>,
    pub saved_before_color_transform: bool,
}

impl ReferenceFrame {
    #[cfg(test)]
    pub fn blank(
        width: usize,
        height: usize,
        num_channels: usize,
        saved_before_color_transform: bool,
    ) -> Result<Self> {
        let frame = (0..num_channels)
            .map(|_| Image::new((width, height)))
            .collect::<Result<_>>()?;
        Ok(Self {
            frame,
            saved_before_color_transform,
        })
    }
    #[cfg(test)]
    pub fn random<R: rand::Rng>(
        mut rng: &mut R,
        width: usize,
        height: usize,
        num_channels: usize,
        saved_before_color_transform: bool,
    ) -> Result<Self> {
        let frame = (0..num_channels)
            .map(|_| Image::new_random((width, height), &mut rng))
            .collect::<Result<_>>()?;
        Ok(Self {
            frame,
            saved_before_color_transform,
        })
    }
}

#[derive(Debug)]
pub struct DecoderState {
    pub(super) file_header: FileHeader,
    pub(super) reference_frames: Arc<[Option<ReferenceFrame>; Self::MAX_STORED_FRAMES]>,
    pub(super) lf_frames: [Option<[Image<f32>; 3]>; Self::NUM_LF_FRAMES],
    // Whether each saved LF frame uses the next, coarser LF frame as its LF source.
    pub(super) lf_frame_uses_next_level: [bool; Self::NUM_LF_FRAMES],
    pub(super) lf_frame_source_shifts: [u8; Self::NUM_LF_FRAMES],
    pub(super) lf_frame_is_lf_image: [bool; Self::NUM_LF_FRAMES],
    pub(super) lf_frame_hshift: [[u8; 3]; Self::NUM_LF_FRAMES],
    pub(super) lf_frame_vshift: [[u8; 3]; Self::NUM_LF_FRAMES],
    pub(super) lf_frame_group_dim: [usize; Self::NUM_LF_FRAMES],
    pub render_spotcolors: bool,
    #[cfg(test)]
    pub use_simple_pipeline: bool,
    #[cfg(test)]
    pub allow_16bit_modular_buffers: bool,
    #[cfg(feature = "allow-decoding-invalid-files")]
    invalid_file_workarounds: crate::api::InvalidFileWorkarounds,
    pub high_precision: bool,
    pub alpha_mode: AlphaMode,
    pub adjust_orientation: bool,
    pub output_downsampling_shift: u32,
    // This rect is already unoriented and downsampled.
    pub output_viewport: Rect,
    pub level5_limits: bool,
    pub sample_limit: Option<usize>,
    // Whether the latest LF frame was fully rendered.
    // If this is set to `true`, early flushing in the main frame
    // (before HF is available) will do nothing.
    pub lf_frame_was_rendered: bool,
    // Whether the requested output is complete using LF data alone, without HF reconstruction.
    pub lf_preview_is_final: bool,
}

impl DecoderState {
    pub const MAX_STORED_FRAMES: usize = 4;
    pub const NUM_LF_FRAMES: usize = 4;

    pub fn keep_slots(&mut self, keep_slots: [bool; 8]) {
        if keep_slots == [true; 8] {
            return;
        }
        let reference_frames = Arc::get_mut(&mut self.reference_frames)
            .expect("remaining references to reference_frames");
        for (i, frame) in reference_frames.iter_mut().enumerate() {
            if !keep_slots[i] {
                *frame = None;
            }
        }
        for (i, frame) in self.lf_frames.iter_mut().enumerate() {
            if !keep_slots[Self::MAX_STORED_FRAMES + i] {
                *frame = None;
                self.lf_frame_uses_next_level[i] = false;
                self.lf_frame_source_shifts[i] = 0;
                self.lf_frame_is_lf_image[i] = false;
                self.lf_frame_hshift[i] = [0; 3];
                self.lf_frame_vshift[i] = [0; 3];
                self.lf_frame_group_dim[i] = 0;
            }
        }
    }

    pub fn new(
        file_header: FileHeader,
        options: &JxlDecoderOptions,
        level5_limits: bool,
        downsampling_shift: u8,
        output_viewport: Rect,
    ) -> Box<Self> {
        Box::new(Self {
            file_header,
            reference_frames: Arc::new([None, None, None, None]),
            lf_frames: std::array::from_fn(|_| None),
            lf_frame_uses_next_level: [false; Self::NUM_LF_FRAMES],
            lf_frame_source_shifts: [0; Self::NUM_LF_FRAMES],
            lf_frame_is_lf_image: [false; Self::NUM_LF_FRAMES],
            lf_frame_hshift: [[0; 3]; Self::NUM_LF_FRAMES],
            lf_frame_vshift: [[0; 3]; Self::NUM_LF_FRAMES],
            lf_frame_group_dim: [0; Self::NUM_LF_FRAMES],
            render_spotcolors: options.render_spot_colors,
            #[cfg(test)]
            use_simple_pipeline: options.test_options.use_simple_pipeline,
            #[cfg(test)]
            allow_16bit_modular_buffers: !options.test_options.disable_16bit_modular_buffers,
            #[cfg(feature = "allow-decoding-invalid-files")]
            invalid_file_workarounds: options.invalid_file_workarounds,
            high_precision: options.high_precision,
            alpha_mode: options.alpha_mode,
            adjust_orientation: options.adjust_orientation,
            output_downsampling_shift: downsampling_shift as u32,
            output_viewport,
            level5_limits,
            sample_limit: options.sample_limit,
            lf_frame_was_rendered: false,
            lf_preview_is_final: false,
        })
    }

    pub(crate) fn bit_reader<'a>(&self, data: &'a [u8]) -> crate::bit_reader::BitReader<'a> {
        #[cfg_attr(not(feature = "allow-decoding-invalid-files"), allow(unused_mut))]
        let mut br = crate::bit_reader::BitReader::new(data);
        #[cfg(feature = "allow-decoding-invalid-files")]
        {
            br.workarounds = self.invalid_file_workarounds;
        }
        br
    }

    pub fn modular_storage(&self) -> ModularStorage {
        #[cfg(test)]
        if !self.allow_16bit_modular_buffers {
            return ModularStorage::I32;
        }
        #[cfg(feature = "allow-decoding-invalid-files")]
        if self.invalid_file_workarounds.disable_16bit_modular_buffers {
            return ModularStorage::I32;
        }
        if self.file_header.image_metadata.modular_16bit_sufficient {
            ModularStorage::I16
        } else {
            ModularStorage::I32
        }
    }

    pub fn extra_channel_info(&self) -> &Vec<ExtraChannelInfo> {
        &self.file_header.image_metadata.extra_channel_info
    }
}

pub struct HfMetadata {
    pub ytox_map: Image<i8>,
    pub ytob_map: Image<i8>,
    pub raw_quant_map: Image<i32>,
    pub transform_map: Image<u8>,
    pub epf_map: Image<u8>,
    pub quant_lf: Image<u8>,
}

pub struct LfImageSplitter<'a> {
    pub channels: [OutputChannelSplitter<'a>; 3],
}

impl<'a> LfImageSplitter<'a> {
    pub fn new(lf_image: &'a mut [Image<f32>; 3]) -> Self {
        let [img0, img1, img2] = lf_image;
        Self {
            channels: [
                OutputChannelSplitter::from_image(img0),
                OutputChannelSplitter::from_image(img1),
                OutputChannelSplitter::from_image(img2),
            ],
        }
    }

    pub fn borrow_rect(&self, channel: usize, rect: Rect) -> OutputChannelRef<'a, '_> {
        self.channels[channel].borrow_typed_rect::<f32>(rect)
    }
}

pub struct HfMetaSplitter<'a> {
    pub ytox_map: OutputChannelSplitter<'a>,
    pub ytob_map: OutputChannelSplitter<'a>,
    pub raw_quant_map: OutputChannelSplitter<'a>,
    pub transform_map: OutputChannelSplitter<'a>,
    pub epf_map: OutputChannelSplitter<'a>,
    pub quant_lf: OutputChannelSplitter<'a>,
}

impl<'a> HfMetaSplitter<'a> {
    pub fn new(hf_meta: &'a mut HfMetadata) -> Self {
        Self {
            ytox_map: OutputChannelSplitter::from_image(&mut hf_meta.ytox_map),
            ytob_map: OutputChannelSplitter::from_image(&mut hf_meta.ytob_map),
            raw_quant_map: OutputChannelSplitter::from_image(&mut hf_meta.raw_quant_map),
            transform_map: OutputChannelSplitter::from_image(&mut hf_meta.transform_map),
            epf_map: OutputChannelSplitter::from_image(&mut hf_meta.epf_map),
            quant_lf: OutputChannelSplitter::from_image(&mut hf_meta.quant_lf),
        }
    }
}

pub struct HfMetaViews<'a, 'b> {
    pub ytox_map: OutputChannelRef<'a, 'b>,
    pub ytob_map: OutputChannelRef<'a, 'b>,
    pub raw_quant_map: OutputChannelRef<'a, 'b>,
    pub transform_map: OutputChannelRef<'a, 'b>,
    pub epf_map: OutputChannelRef<'a, 'b>,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum DataStatus {
    Zero,
    Partial,
    Final,
}

// TODO(veluca): consider merging the modular rendering infra
// with VarDCT rendering infra. That would likely remove the
// need for this custom tracking.
#[derive(Debug)]
struct GroupStatus {
    // Groups that should be rendered on the next call to flush().
    need_vardct_flush: BTreeSet<usize>,
    need_modular_flush: BTreeSet<usize>,
    channel_status: Vec<Vec<DataStatus>>,
    final_vardct_render_done: HashSet<usize>,
    incomplete_groups: usize,
    remaining_groups_per_pass: Vec<usize>,
    progressive_status: Option<JxlProgressiveStatus>,
}

impl GroupStatus {
    fn new(frame_header: &FrameHeader) -> Self {
        let count = frame_header.num_groups();
        let ecs = frame_header.num_extra_channels as usize;
        let progressive_status = (frame_header.is_visible()
            && frame_header.has_lf_frame()
            && frame_header.lf_level == 0)
            .then_some(JxlProgressiveStatus::Pass8x);
        // We don't track noise channels because we pretend they always
        // have the same status as VarDCT channels.
        GroupStatus {
            need_vardct_flush: BTreeSet::new(),
            need_modular_flush: BTreeSet::new(),
            channel_status: vec![vec![DataStatus::Zero; 3 + ecs]; count],
            final_vardct_render_done: HashSet::new(),
            incomplete_groups: count,
            remaining_groups_per_pass: vec![count; frame_header.passes.num_passes as usize],
            progressive_status,
        }
    }

    fn update_status(&mut self, group: usize, channel: usize, status: DataStatus) {
        let ss = &mut self.channel_status[group];
        let all_complete = ss.iter().all(|x| *x == DataStatus::Final);
        ss[channel] = status;
        if !all_complete && ss.iter().all(|x| *x == DataStatus::Final) {
            self.incomplete_groups = self.incomplete_groups.checked_sub(1).unwrap();
        }
    }

    fn colour_complete(&self, group: usize) -> bool {
        self.channel_status[group][..3]
            .iter()
            .all(|x| *x == DataStatus::Final)
    }
}

pub struct Frame {
    pub(super) header: FrameHeader,
    toc: Toc,
    color_channels: usize,
    pub(super) lf_global: Option<LfGlobalState>,
    pub(super) hf_global: Option<HfGlobalState>,
    pub(super) lf_image: Option<[Image<f32>; 3]>,
    pub(super) hf_meta: Option<HfMetadata>,
    pub(super) decoder_state: Box<DecoderState>,
    #[cfg(test)]
    use_simple_pipeline: bool,
    #[cfg(test)]
    render_pipeline: Option<Box<dyn std::any::Any + Send + Sync>>,
    #[cfg(not(test))]
    render_pipeline: Option<Box<crate::render::LowMemoryRenderPipeline>>,
    reference_frame_data: Option<Vec<Image<f32>>>,
    lf_frame_data: Option<[Image<f32>; 3]>,
    // Absolute downsampling shift of lf_frame_data relative to the codestream image.
    lf_frame_data_source_shift: usize,
    section0_render_up_to_date: bool,
    /// All LF groups are decoded and `finalize_lf` has run, so the LF can be rendered.
    lf_finalized: bool,
    group_status: GroupStatus,
    patches: Arc<SharedSnapshot<PatchesDictionary>>,
    splines: Arc<SharedSnapshot<Splines>>,
    noise: Arc<SharedSnapshot<Noise>>,
    lf_quant: Arc<SharedSnapshot<LfQuantFactors>>,
    color_correlation_params: Arc<SharedSnapshot<ColorCorrelationParams>>,
    epf_sigma: Arc<SharedSnapshot<SigmaSource>>,
    // LF groups that received data and thus should trigger a modular
    // re-render of the corresponding groups.
    dirty_lf_groups: BTreeSet<usize>,
    buffer_recycler: Arc<BufferRecycler>,
    // LF groups that received data or have modified neighbors and need to be previewed.
    lf_preview_dirty_groups: BTreeSet<usize>,
    lf_preview_replaces_vardct: bool,
    lf_preview_source_is_lf_image: bool,
    lf_preview_source_uses_next_lf_frame: bool,
    frame_counters: (usize, usize),
}

impl Frame {
    fn downsampling_shift_for_current_frame(&self) -> usize {
        let header = &self.header;
        if header.can_be_referenced
            || header.needs_blending()
            || header.has_patches()
            || header.has_splines()
            || header.has_noise()
        {
            return 0;
        }
        // LF-frame downsampling is only supported when its saved representation can
        // also be used directly by the progressive LF preview. Otherwise retain the
        // native frame grid for frames that may supply LF coefficients to a parent.
        if header.frame_type == FrameType::LFFrame
            && header.lf_level > 0
            && (header.is_visible()
                || header.upsampling != 1
                || header.num_extra_channels != 0
                || header.needs_extend(self.decoder_state.file_header.codestream_image_size())
                || !self.decoder_state.file_header.image_metadata.xyb_encoded
                || !self.decoder_state.file_header.image_metadata.extra_channel_info.is_empty())
        {
            return 0;
        }

        // Annex F.1 scales a frame's dimensions by 2^(3 * lf_level) before output
        // downsampling, so only the remaining shift applies to this frame's channels.
        let base_shift = header.lf_level as usize * 3;
        let mut shift = (self.decoder_state.output_downsampling_shift as usize)
            .saturating_sub(base_shift);

        // When all channels are upsampled by the same factor, that operation can be
        // accounted for by the output downsampling instead of being performed first.
        if header.upsampling > 1
            && shift >= header.upsampling.ilog2() as usize
            && header
                .ec_upsampling
                .iter()
                .all(|&upsampling| upsampling == header.upsampling)
        {
            shift -= header.upsampling.ilog2() as usize;
        }

        // Modular squeeze pyramids can extend beyond the VarDCT LF grid, so keep
        // the full requested shift here. VarDCT pass selection is capped separately.
        shift
    }

    pub(super) fn max_needed_vardct_passes(&self) -> usize {
        if self.header.encoding != Encoding::VarDCT {
            return 0;
        }
        let ds_shift = self.downsampling_shift_for_current_frame();
        if ds_shift == 0 {
            self.header.passes.num_passes as usize
        } else if ds_shift >= 3 {
            0
        } else {
            self.header
                .passes
                .num_passes_for_downsampling(1usize << ds_shift)
        }
    }

    pub fn max_needed_passes(&self) -> usize {
        let num_passes = self.header.passes.num_passes as usize;
        let ds_shift = self.downsampling_shift_for_current_frame();
        if ds_shift == 0 {
            return num_passes;
        }
        
        // VarDCT colour passes are selected from Passes metadata. Modular HF pass
        // availability must not extend that chain. Keep all passes when extra
        // channels are present, since their progressive data can still be required.
        
        if self.header.encoding == Encoding::VarDCT {
            let vardct_passes = if ds_shift >= 3 {
                0
            } else {
                self.header
                    .passes
                    .num_passes_for_downsampling(1usize << ds_shift)
            };
            if self.header.num_extra_channels > 0 {
                num_passes
            } else {
                vardct_passes
            }
        } else {
            (0..num_passes)
                .rev()
                .find(|&pass| {
                    self.lf_global
                        .as_ref()
                        .is_none_or(|lf_global| !lf_global.modular_global.hf_pass_is_empty(pass))
                })
                .map_or(0, |pass| pass + 1)
        }
    }

    pub fn toc(&self) -> &Toc {
        &self.toc
    }

    pub fn header(&self) -> &FrameHeader {
        &self.header
    }

    pub fn progressive_status(&self) -> Option<JxlProgressiveStatus> {
        self.group_status.progressive_status
    }

    fn has_separate_8x_lf(&self) -> bool {
        self.header.num_toc_entries() > 1
            && !(0..self.header.passes.num_passes as usize)
                .any(|p| self.header.passes.pass_status(p) == Some(JxlProgressiveStatus::Pass8x))
    }

    /// Returns `(codestream_bytes_needed, is_lower_bound)` for reaching `target`.
    pub fn codestream_bytes_needed_for_status(
        &self,
        target: JxlProgressiveStatus,
        remaining_sections: usize,
        ready_section_data: usize,
    ) -> (usize, bool) {
        if self.progressive_status().is_some_and(|s| s >= target) {
            return (0, false);
        }

        let is_lower_bound = !self.header.is_visible()
            && !(self.header.frame_type == FrameType::LFFrame
                && self.header.lf_level > 0
                && target == JxlProgressiveStatus::Pass8x);

        let max_toc_idx = if !self.header.is_visible() {
            self.toc.entries.len() - 1
        } else {
            let last_section =
                if target == JxlProgressiveStatus::Pass8x && self.has_separate_8x_lf() {
                    Section::Lf {
                        group: self.header.num_lf_groups() - 1,
                    }
                } else {
                    let num_passes = self.header.passes.num_passes as usize;
                    let pass = (0..num_passes)
                        .find(|&p| self.header.passes.pass_status(p) >= Some(target))
                        .unwrap_or(num_passes - 1);
                    Section::Hf {
                        group: self.header.num_groups() - 1,
                        pass,
                    }
                };
            let max_logical_idx = self.get_section_idx(last_section);
            if self.toc.permuted {
                *self.toc.permutation.0[..=max_logical_idx]
                    .iter()
                    .max()
                    .unwrap() as usize
            } else {
                max_logical_idx
            }
        };

        let popped = self.toc.entries.len().saturating_sub(remaining_sections);
        let needed = self.toc.entries.get(popped..=max_toc_idx).map_or(0, |s| {
            s.iter()
                .map(|&x| x as usize)
                .sum::<usize>()
                .saturating_sub(ready_section_data)
        });
        (needed + usize::from(is_lower_bound), is_lower_bound)
    }

    #[instrument(level = "debug", skip(self), ret)]
    pub fn get_section_idx(&self, section: Section) -> usize {
        if self.header.num_toc_entries() == 1 {
            0
        } else {
            match section {
                Section::LfGlobal => 0,
                Section::Lf { group } => 1 + group,
                Section::HfGlobal => self.header.num_lf_groups() + 1,
                Section::Hf { group, pass } => {
                    2 + self.header.num_lf_groups() + self.header.num_groups() * pass + group
                }
            }
        }
    }

    pub fn can_do_early_rendering(&self) -> bool {
        if matches!(
            self.header.frame_type,
            FrameType::ReferenceOnly | FrameType::SkipProgressive
        ) {
            return false;
        }
        if self.header.has_lf_frame() {
            return true;
        }
        if self.header.encoding == Encoding::VarDCT {
            return false;
        }
        self.lf_global
            .as_ref()
            .map(|x| x.modular_global.can_do_early_partial_render())
            .unwrap_or_default()
    }

    pub fn finalize_lf(&mut self, parallel_runner: &mut dyn JxlParallelRunner) -> Result<()> {
        if self.header.should_do_adaptive_lf_smoothing() {
            let lf_global = self.lf_global.as_mut().unwrap();
            let lf_quant = &lf_global.lf_quant;
            let inv_quant_lf = lf_global.quant_params.as_mut().unwrap().inv_quant_lf();
            let lf_factors = [
                inv_quant_lf * lf_quant.quant_factors[0],
                inv_quant_lf * lf_quant.quant_factors[1],
                inv_quant_lf * lf_quant.quant_factors[2],
            ];
            adaptive_lf_smoothing(
                lf_factors,
                &self.header,
                self.lf_image.as_mut().unwrap(),
                parallel_runner,
            )?;
        }
        // Set EPF sigma values to the correct values if we are doing EPF.
        let upsampling_shift = self.header.upsampling.ilog2();
        let feature_rendering_shift = self.header.feature_rendering_shift(
            upsampling_shift,
            self.decoder_state.output_downsampling_shift,
            self.decoder_state.extra_channel_info(),
        );
        let can_render_features = feature_rendering_shift == upsampling_shift;
        if self.header.restoration_filter.epf_iters > 0 && can_render_features {
            self.epf_sigma.set(SigmaSource::new(
                &self.header,
                self.lf_global.as_ref().unwrap(),
                &self.hf_meta,
            )?);
        }
        self.lf_finalized = true;
        if self.header.encoding == Encoding::VarDCT
            && !self.header.needs_blending()
            && !self.header.can_be_referenced
            && !self.header.has_patches()
            && !self.header.has_splines()
            && !self.header.has_noise()
            && self.header.num_extra_channels == 0
            && self.header.upsampling == 1
            && self.downsampling_shift_for_current_frame() >= 3
        {
            self.lf_preview_dirty_groups.extend(0..self.header.num_groups());
        }
        if self.header.is_visible() && self.has_separate_8x_lf() {
            self.group_status.progressive_status = self
                .group_status
                .progressive_status
                .max(Some(JxlProgressiveStatus::Pass8x));
        }
        Ok(())
    }

    pub fn finalize(mut self: Box<Self>) -> Result<Box<DecoderState>> {
        // First, drop the render pipeline to ensure that no other references to the reference
        // frames are around.
        self.render_pipeline = None;
        // Save reference frame if this frame can be referenced and was actually decoded.
        // If reference_frame_data is None (frame was skipped), we don't save it.
        // Subsequent frames referencing this slot may fail.
        if self.header.can_be_referenced
            && let Some(frame_data) = self.reference_frame_data
        {
            info!("Saving frame in slot {}", self.header.save_as_reference);
            let rf = Arc::get_mut(&mut self.decoder_state.reference_frames)
                .expect("remaining references to reference_frames");
            rf[self.header.save_as_reference as usize] = Some(ReferenceFrame {
                frame: frame_data,
                saved_before_color_transform: self.header.save_before_ct,
            });
        }

        if self.header.lf_level != 0 {
            let slot = (self.header.lf_level - 1) as usize;
            self.decoder_state.lf_frame_uses_next_level[slot] = self.header.has_lf_frame();
            if self.decoder_state.lf_preview_is_final && self.lf_preview_source_uses_next_lf_frame {
                // The next LF frame already supplied the requested output. Retain the link
                // so later frames can follow it, but do not store a redundant reconstruction.
                self.decoder_state.lf_frames[slot] = None;
                self.decoder_state.lf_frame_source_shifts[slot] = 0;
                self.decoder_state.lf_frame_is_lf_image[slot] = false;
                self.decoder_state.lf_frame_hshift[slot] = [0; 3];
                self.decoder_state.lf_frame_vshift[slot] = [0; 3];
                self.decoder_state.lf_frame_group_dim[slot] = 0;
            } else if self.decoder_state.lf_preview_is_final && self.lf_preview_source_is_lf_image {
                self.decoder_state.lf_frames[slot] = self.lf_image;
                self.decoder_state.lf_frame_source_shifts[slot] = (3 * (self.header.lf_level + 1)) as u8;
                self.decoder_state.lf_frame_is_lf_image[slot] = true;
                self.decoder_state.lf_frame_hshift[slot] =
                    std::array::from_fn(|c| self.header.hshift(c) as u8);
                self.decoder_state.lf_frame_vshift[slot] =
                    std::array::from_fn(|c| self.header.vshift(c) as u8);
                self.decoder_state.lf_frame_group_dim[slot] = self.header.group_dim();
            } else {
                self.decoder_state.lf_frames[slot] = self.lf_frame_data;
                self.decoder_state.lf_frame_source_shifts[slot] =
                    self.lf_frame_data_source_shift as u8;
                self.decoder_state.lf_frame_is_lf_image[slot] = false;
                self.decoder_state.lf_frame_hshift[slot] = [0; 3];
                self.decoder_state.lf_frame_vshift[slot] = [0; 3];
                self.decoder_state.lf_frame_group_dim[slot] = 0;
            }
        }
        Ok(self.decoder_state)
    }

    fn modular_color_channels(&self) -> usize {
        if self.header.encoding == Encoding::VarDCT {
            0
        } else {
            self.color_channels
        }
    }
}
