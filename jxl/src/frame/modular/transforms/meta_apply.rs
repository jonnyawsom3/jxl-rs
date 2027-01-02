// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use std::collections::HashSet;

use num_traits::FromPrimitive;

use super::{RctOp, RctPermutation};
use crate::error::{Error, Result};
use crate::frame::modular::buffers::NeededBorders;
use crate::frame::modular::transforms::step::{TransformStep, TransformStepChunk};
use crate::frame::modular::{
    ChannelInfo, ModularBuffer, ModularBufferInfo, ModularGridKind, ModularStorage, Predictor,
    max_channels, max_modular_transforms,
};
use crate::headers::frame_header::FrameHeader;
use crate::headers::modular::TransformId;
use crate::headers::{self};
use crate::image::Rect;
use crate::util::ShiftRightCeil;
use crate::util::sync::atomic::AtomicUsize;
use crate::util::tracing_wrappers::*;

fn step_io(step: &TransformStep) -> (Vec<usize>, Vec<usize>) {
    match step {
        TransformStep::Rct {
            buf_in, buf_out, ..
        } => (buf_in.to_vec(), buf_out.to_vec()),
        TransformStep::Palette {
            buf_in,
            buf_pal,
            buf_out,
            ..
        } => (vec![*buf_in, *buf_pal], buf_out.clone()),
        TransformStep::HSqueeze {
            buf_in, buf_out, ..
        }
        | TransformStep::VSqueeze {
            buf_in, buf_out, ..
        } => (buf_in.to_vec(), vec![*buf_out]),
        TransformStep::Output { .. } => unreachable!(),
    }
}

fn resolve_alias(mut buffer: usize, aliases: &[Option<usize>]) -> usize {
    while let Some(next) = aliases[buffer] {
        buffer = next;
    }
    buffer
}

fn merge_target_shift(slot: &mut Option<(usize, usize)>, incoming: Option<(usize, usize)>) {
    match (*slot, incoming) {
        (_, None) => {}
        (None, Some(t)) => *slot = Some(t),
        (Some(a), Some(b)) => *slot = Some((a.0.min(b.0), a.1.min(b.1))),
    }
}

fn squeeze_residual_is_averaged_out(
    residual_shift: Option<(usize, usize)>,
    target_shift: Option<(usize, usize)>,
    horizontal: bool,
) -> bool {
    residual_shift.zip(target_shift).is_some_and(
        |(r, t)| {
            if horizontal { r.0 <= t.0 } else { r.1 <= t.1 }
        },
    )
}

fn remap_step(step: &mut TransformStep, aliases: &[Option<usize>]) {
    let remap = |buffer: &mut usize| *buffer = resolve_alias(*buffer, aliases);
    match step {
        TransformStep::Rct {
            buf_in, buf_out, ..
        } => {
            for buffer in buf_in.iter_mut().chain(buf_out.iter_mut()) {
                remap(buffer);
            }
        }
        TransformStep::Palette {
            buf_in,
            buf_pal,
            buf_out,
            ..
        } => {
            remap(buf_in);
            remap(buf_pal);
            for buffer in buf_out {
                remap(buffer);
            }
        }
        TransformStep::HSqueeze {
            buf_in, buf_out, ..
        }
        | TransformStep::VSqueeze {
            buf_in, buf_out, ..
        } => {
            for buffer in buf_in {
                remap(buffer);
            }
            remap(buf_out);
        }
        TransformStep::Output { .. } => unreachable!(),
    }
}

fn update_output_info(buffer_info: &mut [ModularBufferInfo], step: &TransformStep) {
    match step {
        TransformStep::Rct {
            buf_in, buf_out, ..
        } => {
            for (&input, &output) in buf_in.iter().zip(buf_out) {
                let input_info = buffer_info[input].info;
                let output_info = &mut buffer_info[output].info;
                output_info.size = input_info.size;
                output_info.shift = input_info.shift;
            }
        }
        TransformStep::Palette {
            buf_in, buf_out, ..
        } => {
            let input_info = buffer_info[*buf_in].info;
            for &output in buf_out {
                let output_info = &mut buffer_info[output].info;
                output_info.size = input_info.size;
                output_info.shift = input_info.shift;
            }
        }
        TransformStep::HSqueeze {
            buf_in, buf_out, ..
        }
        | TransformStep::VSqueeze {
            buf_in, buf_out, ..
        } => {
            let avg = buffer_info[buf_in[0]].info;
            let residual = buffer_info[buf_in[1]].info;
            let horizontal = matches!(step, TransformStep::HSqueeze { .. });
            let output = &mut buffer_info[*buf_out].info;
            output.shift = avg.shift.map(|(x, y)| {
                if horizontal {
                    (x.saturating_sub(1), y)
                } else {
                    (x, y.saturating_sub(1))
                }
            });
            output.size = if horizontal {
                (avg.size.0 + residual.size.0, avg.size.1)
            } else {
                (avg.size.0, avg.size.1 + residual.size.1)
            };
        }
        TransformStep::Output { .. } => unreachable!(),
    }
}

/// Replaces inverse squeeze steps that are averaged out by the requested per-channel
/// output shift (`target_shifts`) with their average-channel input.
fn prune_squeeze_dependencies(
    buffer_info: &mut [ModularBufferInfo],
    transform_steps: Vec<TransformStep>,
    target_shifts: &[(usize, usize)],
) -> (Vec<TransformStep>, HashSet<usize>) {
    let original_info: Vec<_> = buffer_info.iter().map(|info| info.info).collect();
    let output_channels: Vec<_> = buffer_info
        .iter()
        .enumerate()
        .filter_map(|(idx, info)| info.info.output_channel_idx.map(|channel| (idx, channel)))
        .collect();

    // Determine each initial channel's deepest squeeze average shift so that color channels
    // (e.g. default_squeeze with an extra 4:2:0 preview squeeze on chroma) are capped to a
    // common achievable shift delta and never leave chroma coarser than luma.
    let mut deepest_avg: Vec<usize> = (0..buffer_info.len()).collect();
    for step in &transform_steps {
        match step {
            TransformStep::Rct {
                buf_in, buf_out, ..
            } => {
                for (&inp, &out) in buf_in.iter().zip(buf_out) {
                    for slot in &mut deepest_avg[..target_shifts.len()] {
                        if *slot == out {
                            *slot = inp;
                        }
                    }
                }
            }
            TransformStep::HSqueeze {
                buf_in, buf_out, ..
            }
            | TransformStep::VSqueeze {
                buf_in, buf_out, ..
            } => {
                for slot in &mut deepest_avg[..target_shifts.len()] {
                    if *slot == *buf_out {
                        *slot = buf_in[0];
                    }
                }
            }
            TransformStep::Palette { .. } | TransformStep::Output { .. } => {}
        }
    }

    let mut effective_targets: Vec<(usize, usize)> = target_shifts
        .iter()
        .enumerate()
        .map(|(i, &(tx, ty))| {
            let max_shift = buffer_info[deepest_avg[i]].info.shift.unwrap_or((tx, ty));
            let orig_shift = original_info[i].shift.unwrap_or((0, 0));
            (
                tx.min(max_shift.0).max(orig_shift.0),
                ty.min(max_shift.1).max(orig_shift.1),
            )
        })
        .collect();

    // Keep color channels (output_channel_idx < 3) on a shared shift delta so chroma
    // channels never stop at a coarser level than luma.
    let color_indices: Vec<usize> = output_channels
        .iter()
        .filter_map(|&(buf, chan)| (chan < 3).then_some(buf))
        .collect();
    if color_indices.len() > 1 {
        let mut common_delta = (usize::MAX, usize::MAX);
        for &idx in &color_indices {
            if let Some((ox, oy)) = original_info[idx].shift {
                let (tx, ty) = effective_targets[idx];
                common_delta.0 = common_delta.0.min(tx.saturating_sub(ox));
                common_delta.1 = common_delta.1.min(ty.saturating_sub(oy));
            }
        }
        if common_delta != (usize::MAX, usize::MAX) {
            for &idx in &color_indices {
                if let Some((ox, oy)) = original_info[idx].shift {
                    effective_targets[idx] = (ox + common_delta.0, oy + common_delta.1);
                }
            }
        }
    }

    let mut needed: HashSet<usize> = output_channels.iter().map(|&(buffer, _)| buffer).collect();
    let mut aliases = vec![None; buffer_info.len()];
    let mut keep_step = vec![false; transform_steps.len()];
    let mut channel_targets: Vec<Option<(usize, usize)>> = vec![None; buffer_info.len()];
    for (idx, &target) in effective_targets.iter().enumerate() {
        channel_targets[idx] = Some(target);
    }

    // Transform metadata is stored in forward order: each step's output is closer to the
    // final image, and its inputs are closer to the coded bitstream.
    for (step_idx, step) in transform_steps.iter().enumerate() {
        let (_, outputs) = step_io(step);
        if !outputs
            .iter()
            .any(|&buffer| needed.contains(&resolve_alias(buffer, &aliases)))
        {
            continue;
        }

        match step {
            TransformStep::HSqueeze {
                buf_in, buf_out, ..
            }
            | TransformStep::VSqueeze {
                buf_in, buf_out, ..
            } => {
                let horizontal = matches!(step, TransformStep::HSqueeze { .. });
                let output = resolve_alias(*buf_out, &aliases);
                let tshift = channel_targets[output];
                let residual_info = buffer_info[buf_in[1]].info;
                let output_info = buffer_info[*buf_out].info;
                let is_averaged_out =
                    squeeze_residual_is_averaged_out(residual_info.shift, tshift, horizontal);

                if is_averaged_out && !output_info.followed_by_palette {
                    let average = resolve_alias(buf_in[0], &aliases);
                    if output != average {
                        aliases[output] = Some(average);
                        needed.remove(&output);
                        needed.insert(average);
                        merge_target_shift(&mut channel_targets[average], tshift);
                    }
                } else {
                    keep_step[step_idx] = true;
                    let avg = resolve_alias(buf_in[0], &aliases);
                    let res = resolve_alias(buf_in[1], &aliases);
                    needed.insert(avg);
                    needed.insert(res);
                    merge_target_shift(&mut channel_targets[avg], tshift);
                }
            }
            TransformStep::Rct {
                buf_in, buf_out, ..
            } => {
                keep_step[step_idx] = true;
                for (&inp, &out) in buf_in.iter().zip(buf_out) {
                    let inp = resolve_alias(inp, &aliases);
                    let out = resolve_alias(out, &aliases);
                    needed.insert(inp);
                    let out_target = channel_targets[out];
                    merge_target_shift(&mut channel_targets[inp], out_target);
                }
            }
            TransformStep::Palette { .. } => {
                keep_step[step_idx] = true;
                let (inputs, _) = step_io(step);
                needed.extend(
                    inputs
                        .into_iter()
                        .map(|buffer| resolve_alias(buffer, &aliases)),
                );
            }
            TransformStep::Output { .. } => unreachable!(),
        }
    }

    let mut retained_steps = Vec::new();
    for (step_idx, mut step) in transform_steps.iter().cloned().enumerate() {
        if keep_step[step_idx] {
            remap_step(&mut step, &aliases);
            retained_steps.push(step);
        }
    }

    for step in retained_steps.iter().rev() {
        update_output_info(buffer_info, step);
    }

    let rct_inputs_match = retained_steps.iter().all(|step| match step {
        TransformStep::Rct { buf_in, .. } => {
            let first = buffer_info[buf_in[0]].info;
            buf_in[1..].iter().all(|&b| {
                let info = buffer_info[b].info;
                info.size == first.size && info.shift == first.shift
            })
        }
        _ => true,
    });

    let all_channels_valid = rct_inputs_match
        && output_channels.iter().all(|&(buffer, _)| {
            let orig = original_info[buffer];
            let cand = buffer_info[resolve_alias(buffer, &aliases)].info;
            let eff_target = effective_targets[buffer];
            let max_target = target_shifts[buffer];
            let (Some((ox, oy)), Some((cx, cy))) = (orig.shift, cand.shift) else {
                return false;
            };
            if cx < ox || cy < oy || cx > max_target.0 || cy > max_target.1 {
                return false;
            }
            let expected_size = (
                orig.size.0.div_ceil(1usize << (cx - ox)),
                orig.size.1.div_ceil(1usize << (cy - oy)),
            );
            if cand.size != expected_size {
                return false;
            }
            // If any squeeze was pruned on this channel, ensure it landed on its exact
            // effective target grid rather than leaving a partial mismatch.
            (cx, cy) == (ox, oy) || (cx, cy) == eff_target
        });

    if !all_channels_valid {
        for (info, original) in buffer_info.iter_mut().zip(&original_info) {
            info.info = *original;
        }
        aliases.fill(None);
        needed.clear();
        needed.extend(output_channels.iter().map(|&(buffer, _)| buffer));
        keep_step.fill(false);

        for (step_idx, step) in transform_steps.iter().enumerate() {
            let (inputs, outputs) = step_io(step);
            if outputs.iter().any(|buffer| needed.contains(buffer)) {
                keep_step[step_idx] = true;
                needed.extend(inputs);
            }
        }

        retained_steps.clear();
        retained_steps.extend(
            transform_steps
                .iter()
                .cloned()
                .enumerate()
                .filter_map(|(step_idx, step)| keep_step[step_idx].then_some(step)),
        );
        for step in retained_steps.iter().rev() {
            update_output_info(buffer_info, step);
        }
    }

    for (buffer, _) in &output_channels {
        buffer_info[*buffer].info.output_channel_idx = None;
    }
    for (buffer, channel) in output_channels {
        let output = resolve_alias(buffer, &aliases);
        buffer_info[output].info.output_channel_idx = Some(channel);
    }

    let needed = needed
        .into_iter()
        .map(|buffer| resolve_alias(buffer, &aliases))
        .collect();
    (retained_steps, needed)
}

#[instrument(level = "trace", err)]
fn check_equal_channels(
    channels: &[(usize, ChannelInfo)],
    first_chan: usize,
    num: usize,
) -> Result<()> {
    if first_chan + num > channels.len() {
        return Err(Error::InvalidChannelRange(
            first_chan,
            first_chan + num,
            channels.len(),
        ));
    }
    for inc in 1..num {
        if !channels[first_chan]
            .1
            .is_equivalent(&channels[first_chan + inc].1)
        {
            return Err(Error::MixingDifferentChannels);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn meta_apply_single_transform(
    transform: &headers::modular::Transform,
    header: &headers::modular::GroupHeader,
    channels: &mut Vec<(usize, ChannelInfo)>,
    transform_steps: &mut Vec<TransformStep>,
    mut add_transform_buffer: impl FnMut(ChannelInfo, String) -> usize,
    cumulative_palette_samples: &mut usize,
    max_palette_samples: usize,
    level5_limits: bool,
) -> Result<()> {
    match transform.id {
        TransformId::Rct => {
            let begin_channel = transform.begin_channel as usize;
            let op = RctOp::from_u32(transform.rct_type % 7).unwrap();
            let perm = RctPermutation::from_u32(transform.rct_type / 7)
                .expect("header decoding should ensure rct_type < 42");
            check_equal_channels(channels, begin_channel, 3)?;
            let mut buf_in = [0; 3];
            let buf_out = [
                channels[begin_channel].0,
                channels[begin_channel + 1].0,
                channels[begin_channel + 2].0,
            ];
            for i in 0..3 {
                let c = &mut channels[begin_channel + i];
                let mut info = c.1;
                info.output_channel_idx = None;
                c.0 = add_transform_buffer(
                    info,
                    format!(
                        "RCT (op {op:?} perm {perm:?}) starting at channel {begin_channel}, \
			 input {i}"
                    ),
                );
                buf_in[i] = c.0;
            }
            transform_steps.push(TransformStep::Rct {
                buf_out,
                buf_in,
                op,
                perm,
            });
            trace!("applied RCT: {channels:?}");
        }
        TransformId::Squeeze => {
            let steps = if transform.squeezes.is_empty() {
                super::squeeze::default_squeeze(channels)
            } else {
                transform.squeezes.clone()
            };
            for step in steps {
                super::squeeze::check_squeeze_params(channels, &step)?;
                let in_place = step.in_place;
                let horizontal = step.horizontal;
                let begin_channel = step.begin_channel as usize;
                let num_channels = step.num_channels as usize;
                let end_channel = begin_channel + num_channels;
                let new_chan_offset = if in_place {
                    end_channel
                } else {
                    channels.len()
                };
                let max_channels = max_channels(level5_limits);
                for ic in 0..num_channels {
                    let chan = &channels[begin_channel + ic].1;
                    let new_shift = if let Some(shift) = chan.shift {
                        if shift.0 > 30 || shift.1 > 30 {
                            return Err(Error::TooManySqueezes);
                        }
                        if horizontal {
                            Some((shift.0 + 1, shift.1))
                        } else {
                            Some((shift.0, shift.1 + 1))
                        }
                    } else {
                        None
                    };
                    let w = chan.size.0;
                    let h = chan.size.1;
                    let (new_size_0, new_size_1) = if horizontal {
                        ((w.div_ceil(2), h), (w - w.div_ceil(2), h))
                    } else {
                        ((w, h.div_ceil(2)), (w, h - h.div_ceil(2)))
                    };
                    let new_0 = ChannelInfo {
                        output_channel_idx: None,
                        shift: new_shift,
                        size: new_size_0,
                        bit_depth: chan.bit_depth,
                        followed_by_palette: chan.followed_by_palette,
                    };
                    let buf_0 = add_transform_buffer(
                        new_0,
                        format!("Squeezed channel, original channel {}", begin_channel + ic),
                    );
                    let new_1 = ChannelInfo {
                        output_channel_idx: None,
                        shift: new_shift,
                        size: new_size_1,
                        bit_depth: chan.bit_depth,
                        followed_by_palette: chan.followed_by_palette,
                    };
                    let buf_1 = add_transform_buffer(
                        new_1,
                        format!("Squeeze residual, original channel {}", begin_channel + ic),
                    );
                    let buf_out = channels[begin_channel + ic].0;
                    if horizontal {
                        transform_steps.push(TransformStep::HSqueeze {
                            buf_in: [buf_0, buf_1],
                            buf_out,
                            upsample: None,
                        });
                    } else {
                        transform_steps.push(TransformStep::VSqueeze {
                            buf_in: [buf_0, buf_1],
                            buf_out,
                            upsample: None,
                        });
                    }
                    channels[begin_channel + ic] = (buf_0, new_0);
                    channels.insert(new_chan_offset + ic, (buf_1, new_1));
                    if channels.len() > max_channels {
                        return Err(Error::level_limit(
                            level5_limits,
                            "modular channels",
                            channels.len() as u64,
                            max_channels as u64,
                        ));
                    }
                    trace!("applied squeeze: {channels:?}");
                }
            }
        }
        TransformId::Palette => {
            let begin_channel = transform.begin_channel as usize;
            let num_channels = transform.num_channels as usize;
            let num_colors = transform.num_colors as usize;
            let num_deltas = transform.num_deltas as usize;
            let pred = Predictor::from_u32(transform.predictor_id)
                .expect("header decoding should ensure a valid predictor");
            check_equal_channels(channels, begin_channel, num_channels)?;

            let palette_samples = (num_colors + num_deltas).saturating_mul(num_channels);
            *cumulative_palette_samples =
                cumulative_palette_samples.saturating_add(palette_samples);
            if *cumulative_palette_samples > max_palette_samples {
                return Err(Error::PaletteTooLarge(
                    *cumulative_palette_samples,
                    max_palette_samples,
                ));
            }

            // We already checked the bit_depth for all channels from `begin_channel` is
            // equal in the line above.
            let bit_depth = channels[begin_channel].1.bit_depth;
            let pchan_info = ChannelInfo {
                output_channel_idx: None,
                shift: None,
                size: (num_colors + num_deltas, num_channels),
                bit_depth,
                followed_by_palette: false,
            };
            let pchan = add_transform_buffer(
                pchan_info,
                format!(
                    "Palette for palette transform starting at channel {begin_channel} with {num_channels} channels",
                ),
            );
            let mut inchan_info = channels[begin_channel].1;
            inchan_info.output_channel_idx = None;
            inchan_info.followed_by_palette = true;
            let inchan = add_transform_buffer(
                inchan_info,
                format!(
                    "Pixel data for palette transform starting at channel {begin_channel} with \
		     {num_channels} channels",
                ),
            );
            transform_steps.push(TransformStep::Palette {
                buf_in: inchan,
                buf_pal: pchan,
                buf_out: channels[begin_channel..(begin_channel + num_channels)]
                    .iter()
                    .map(|x| x.0)
                    .collect(),
                num_deltas,
                predictor: pred,
                wp_header: header.wp_header.clone(),
            });
            channels.drain(begin_channel + 1..begin_channel + num_channels);
            channels[begin_channel] = (inchan, inchan_info);
            channels.insert(0, (pchan, pchan_info));
            trace!("applied palette: {channels:?}");
        }
        TransformId::Invalid => {
            unreachable!("header decoding for invalid transforms should fail");
        }
    }
    Ok(())
}

pub(crate) struct MetaApplyResult {
    pub buffer_info: Vec<ModularBufferInfo>,
    pub transform_steps: Vec<TransformStep>,
    pub needed_buffers: Option<HashSet<usize>>,
}

#[instrument(level = "trace", ret)]
pub(crate) fn meta_apply_transforms(
    channels: &[ChannelInfo],
    header: &headers::modular::GroupHeader,
    max_palette_samples: usize,
    storage: ModularStorage,
    level5_limits: bool,
    target_shifts: Option<&[(usize, usize)]>,
) -> Result<MetaApplyResult> {
    let max_transforms = max_modular_transforms(level5_limits);
    if header.transforms.len() > max_transforms {
        return Err(Error::level_limit(
            level5_limits,
            "modular transforms",
            header.transforms.len() as u64,
            max_transforms as u64,
        ));
    }
    let max_channels = max_channels(level5_limits);
    if channels.len() > max_channels {
        return Err(Error::level_limit(
            level5_limits,
            "modular channels",
            channels.len() as u64,
            max_channels as u64,
        ));
    }

    let channels_count = channels.len();
    let mut buffer_info = vec![];
    let mut transform_steps = vec![];
    // (buffer id, channel info)
    let mut channels: Vec<_> = channels.iter().cloned().enumerate().collect();

    // First, add all the pre-transform channels to the buffer list.
    for chan in channels.iter() {
        buffer_info.push(ModularBufferInfo {
            info: chan.1,
            coded_channel_id: -1,
            description: format!(
                "Input channel {}, size {}x{}",
                chan.0, chan.1.size.0, chan.1.size.1
            ),
            // To be filled by make_grids.
            grid_kind: ModularGridKind::None,
            grid_shape: (0, 0),
            buffer_grid: vec![],
            storage,
        });
    }

    let mut add_transform_buffer = |info, description| {
        buffer_info.push(ModularBufferInfo {
            info,
            coded_channel_id: -1,
            description,
            // To be filled by make_grids.
            grid_kind: ModularGridKind::None,
            grid_shape: (0, 0),
            buffer_grid: vec![],
            storage,
        });
        buffer_info.len() - 1
    };

    let mut cumulative_palette_samples = 0;
    // Apply transforms to the channel list.
    for transform in &header.transforms {
        meta_apply_single_transform(
            transform,
            header,
            &mut channels,
            &mut transform_steps,
            &mut add_transform_buffer,
            &mut cumulative_palette_samples,
            max_palette_samples,
            level5_limits,
        )?;
        if channels.len() > max_channels {
            return Err(Error::level_limit(
                level5_limits,
                "modular channels",
                channels.len() as u64,
                max_channels as u64,
            ));
        }
    }

    // All the channels left over at the end of applying transforms are the channels that are
    // actually coded.
    let needed_buffers = if let Some(target_shifts) = target_shifts
        && target_shifts.len() == channels_count
        && target_shifts
            .iter()
            .zip(&buffer_info[..channels_count])
            .any(|(&(tx, ty), bi)| bi.info.shift.is_some_and(|(ox, oy)| tx > ox || ty > oy))
        && header
            .transforms
            .iter()
            .any(|transform| transform.id == TransformId::Squeeze)
        && !header
            .transforms
            .iter()
            .any(|transform| transform.id == TransformId::Palette)
    {
        let (steps, needed) =
            prune_squeeze_dependencies(&mut buffer_info, transform_steps, target_shifts);
        transform_steps = steps;
        Some(needed)
    } else {
        None
    };

    for (chid, chan) in channels.iter().enumerate() {
        buffer_info[chan.0].coded_channel_id = chid as isize;
    }

    #[cfg(feature = "tracing")]
    for (i, transform) in transform_steps.iter().enumerate() {
        trace!("Transform step {i}: {transform:?}");
    }

    Ok(MetaApplyResult {
        buffer_info,
        transform_steps,
        needed_buffers,
    })
}

#[instrument(level = "trace", skip_all, ret, err)]
pub fn make_grids(
    frame_header: &FrameHeader,
    transform_steps: Vec<TransformStep>,
    section_buffer_indices: &[Vec<usize>],
    buffer_info: &mut Vec<ModularBufferInfo>,
    color_channels: usize,
) -> Result<Vec<TransformStepChunk>> {
    // Initialize grid sizes, starting from coded channels.
    for i in section_buffer_indices[1].iter() {
        buffer_info[*i].grid_kind = ModularGridKind::Lf;
    }
    for buffer_indices in section_buffer_indices.iter().skip(2) {
        for i in buffer_indices.iter() {
            buffer_info[*i].grid_kind = ModularGridKind::Hf;
        }
    }

    trace!(?buffer_info, "post set grid kind for coded channels");

    // Transforms can be un-applied in the opposite order they appear with in the array,
    // so we can use that information to propagate grid kinds.

    for step in transform_steps.iter().rev() {
        match step {
            TransformStep::Rct {
                buf_in, buf_out, ..
            } => {
                let grid_out = buf_in
                    .iter()
                    .map(|&b| buffer_info[b].grid_kind)
                    .max()
                    .unwrap();
                for &b in buf_out {
                    buffer_info[b].grid_kind = grid_out;
                }
            }
            TransformStep::Palette {
                buf_in, buf_out, ..
            } => {
                for buf in buf_out.iter() {
                    buffer_info[*buf].grid_kind = buffer_info[*buf_in].grid_kind;
                }
            }
            TransformStep::HSqueeze {
                buf_in, buf_out, ..
            }
            | TransformStep::VSqueeze {
                buf_in, buf_out, ..
            } => {
                let mut grid_kind = buffer_info[buf_in[0]]
                    .grid_kind
                    .max(buffer_info[buf_in[1]].grid_kind);
                if grid_kind == ModularGridKind::None
                    && !buffer_info[*buf_out]
                        .info
                        .is_meta_or_small(frame_header.group_dim())
                {
                    // The inputs are read through the grid of the output, with half as large
                    // tiles in the squeezed direction, so 1px tiles cannot be used. Keep the
                    // output in a single buffer, like its inputs, in that case.
                    let shift = buffer_info[*buf_out].info.shift.unwrap();
                    let dim = ModularGridKind::Hf.grid_dim(frame_header, shift);
                    let vertical = matches!(step, TransformStep::VSqueeze { .. });
                    if (if vertical { dim.1 } else { dim.0 }) > 1 {
                        grid_kind = ModularGridKind::Hf;
                    }
                }
                buffer_info[*buf_out].grid_kind = grid_kind;
            }
            TransformStep::Output { .. } => {
                unreachable!()
            }
        }
    }

    for buf in buffer_info.iter() {
        if buf.grid_kind != ModularGridKind::None && buf.info.size.0 > 0 && buf.info.size.1 > 0 {
            let dim = buf
                .grid_kind
                .grid_dim(frame_header, buf.info.shift.unwrap());
            if dim.0 == 0 || dim.1 == 0 {
                return Err(Error::TooManySqueezes);
            }
        }
    }

    // Set grid shapes.
    for buf in buffer_info.iter_mut() {
        buf.grid_shape = buf.grid_kind.grid_shape(frame_header);
    }

    trace!(?buffer_info, "post propagate grid kind");

    let get_grid_indices = |shape: (usize, usize)| {
        (0..shape.1).flat_map(move |y| (0..shape.0).map(move |x| (x as isize, y as isize)))
    };

    // Create grids.
    for g in buffer_info.iter_mut() {
        g.buffer_grid = get_grid_indices(g.grid_shape)
            .map(|(x, y)| {
                ModularBuffer::new(
                    g.get_grid_rect(frame_header, g.grid_kind, (x as usize, y as usize))
                        .size,
                )
            })
            .collect();
    }

    trace!(?buffer_info, "with grids");

    let add_transform_step =
        |transform: &TransformStep,
         grid_pos: (isize, isize),
         grid_transform_steps: &mut Vec<TransformStepChunk>| {
            let ts = grid_transform_steps.len();
            grid_transform_steps.push(TransformStepChunk {
                step: transform.clone(),
                grid_pos: (grid_pos.0 as usize, grid_pos.1 as usize),
                missing_final_deps: 0,
                missing_deps: AtomicUsize::new(0),
            });
            ts
        };

    let add_grid_use = |ts: usize,
                        input_buffer_idx: usize,
                        output_grid_kind: ModularGridKind,
                        output_grid_shape: (usize, usize),
                        output_grid_pos: (isize, isize),
                        needed_borders: NeededBorders,
                        grid_transform_steps: &mut Vec<TransformStepChunk>,
                        buffer_info: &mut Vec<ModularBufferInfo>| {
        let output_grid_size = (output_grid_shape.0 as isize, output_grid_shape.1 as isize);
        if output_grid_pos.0 < 0
            || output_grid_pos.0 >= output_grid_size.0
            || output_grid_pos.1 < 0
            || output_grid_pos.1 >= output_grid_size.1
        {
            // Skip adding uses of non-existent grid positions.
            return;
        }
        let output_grid_pos = (output_grid_pos.0 as usize, output_grid_pos.1 as usize);
        let input_grid_pos =
            buffer_info[input_buffer_idx].get_grid_idx(output_grid_kind, output_grid_pos);
        let grid = &mut buffer_info[input_buffer_idx].buffer_grid[input_grid_pos];
        grid.needed_borders.topbottom |= needed_borders.topbottom;
        grid.needed_borders.leftright |= needed_borders.leftright;
        if needed_borders.is_empty() {
            grid.full_uses_count_final += 1;
        }
        if !grid.used_by_transforms_final.contains(&ts) {
            grid_transform_steps[ts].missing_final_deps += 1;
            grid.used_by_transforms_final.push(ts);
        }
    };

    // Add grid-ed transforms.
    let mut grid_transform_steps = vec![];

    for transform in transform_steps {
        match &transform {
            TransformStep::Rct {
                buf_in, buf_out, ..
            } => {
                // Easy case: we just depend on the 3 input buffers in the same location.
                let out_kind = buffer_info[buf_out[0]].grid_kind;
                let out_shape = buffer_info[buf_out[0]].grid_shape;
                for (x, y) in get_grid_indices(out_shape) {
                    let ts = add_transform_step(&transform, (x, y), &mut grid_transform_steps);
                    for bin in buf_in {
                        add_grid_use(
                            ts,
                            *bin,
                            out_kind,
                            out_shape,
                            (x, y),
                            NeededBorders::NONE,
                            &mut grid_transform_steps,
                            buffer_info,
                        );
                    }
                }
            }
            TransformStep::Palette {
                buf_in,
                buf_pal,
                buf_out,
                predictor,
                ..
            } if predictor.requires_full_row() => {
                // Delta palette with AverageAll or Weighted. Those are special, because we can
                // only make progress one full image row at a time (since we need decoded values
                // from the previous row or two rows).
                let out_kind = buffer_info[buf_out[0]].grid_kind;
                let out_shape = buffer_info[buf_out[0]].grid_shape;
                let mut ts = 0;
                for (x, y) in get_grid_indices(out_shape) {
                    if x == 0 {
                        ts = add_transform_step(&transform, (x, y), &mut grid_transform_steps);
                        add_grid_use(
                            ts,
                            *buf_pal,
                            out_kind,
                            out_shape,
                            (x, y),
                            NeededBorders::NONE,
                            &mut grid_transform_steps,
                            buffer_info,
                        );
                    }
                    add_grid_use(
                        ts,
                        *buf_in,
                        out_kind,
                        out_shape,
                        (x, y),
                        NeededBorders::NONE,
                        &mut grid_transform_steps,
                        buffer_info,
                    );
                    for out in buf_out.iter() {
                        add_grid_use(
                            ts,
                            *out,
                            out_kind,
                            out_shape,
                            (x, y - 1),
                            NeededBorders::TOPBOTTOM,
                            &mut grid_transform_steps,
                            buffer_info,
                        );
                    }
                }
            }
            TransformStep::Palette {
                buf_in,
                buf_pal,
                buf_out,
                predictor,
                ..
            } => {
                // Maybe-delta palette: we depend on the palette and the input buffer in the same
                // location. We may also depend on other grid positions in the output buffer,
                // according to the used predictor.
                let out_kind = buffer_info[buf_out[0]].grid_kind;
                let out_shape = buffer_info[buf_out[0]].grid_shape;
                for (x, y) in get_grid_indices(out_shape) {
                    let ts = add_transform_step(&transform, (x, y), &mut grid_transform_steps);
                    add_grid_use(
                        ts,
                        *buf_pal,
                        out_kind,
                        out_shape,
                        (x, y),
                        NeededBorders::NONE,
                        &mut grid_transform_steps,
                        buffer_info,
                    );
                    add_grid_use(
                        ts,
                        *buf_in,
                        out_kind,
                        out_shape,
                        (x, y),
                        NeededBorders::NONE,
                        &mut grid_transform_steps,
                        buffer_info,
                    );
                    let offsets = match predictor {
                        Predictor::Zero => [].as_slice(),
                        _ => &[(0, -1), (-1, 0), (-1, -1)],
                    };
                    for &(dx, dy) in offsets {
                        let borders = NeededBorders {
                            topbottom: dy != 0,
                            leftright: dx != 0 && dy == 0,
                        };
                        for out in buf_out.iter() {
                            add_grid_use(
                                ts,
                                *out,
                                out_kind,
                                out_shape,
                                (x + dx, y + dy),
                                borders,
                                &mut grid_transform_steps,
                                buffer_info,
                            );
                        }
                    }
                }
            }
            TransformStep::HSqueeze {
                buf_in, buf_out, ..
            }
            | TransformStep::VSqueeze {
                buf_in, buf_out, ..
            } => {
                let vertical = matches!(transform, TransformStep::VSqueeze { .. });
                let out_kind = buffer_info[*buf_out].grid_kind;
                let out_shape = buffer_info[*buf_out].grid_shape;
                for (x, y) in get_grid_indices(out_shape) {
                    let ts = add_transform_step(&transform, (x, y), &mut grid_transform_steps);
                    // Average and residuals from the same position
                    for bin in buf_in {
                        add_grid_use(
                            ts,
                            *bin,
                            out_kind,
                            out_shape,
                            (x, y),
                            NeededBorders::NONE,
                            &mut grid_transform_steps,
                            buffer_info,
                        );
                    }
                    // 3x3 neighbor grid positions for upsampling & next average
                    let cur_grid =
                        buffer_info[buf_in[0]].get_grid_idx(out_kind, (x as usize, y as usize));
                    for dx in -1..=1 {
                        for dy in -1..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let target_x = (x + dx).clamp(0, out_shape.0 as isize - 1);
                            let target_y = (y + dy).clamp(0, out_shape.1 as isize - 1);
                            let target_grid = buffer_info[buf_in[0]]
                                .get_grid_idx(out_kind, (target_x as usize, target_y as usize));
                            if target_grid != cur_grid {
                                let borders = NeededBorders {
                                    topbottom: dy != 0,
                                    leftright: dx != 0 && dy == 0,
                                };
                                add_grid_use(
                                    ts,
                                    buf_in[0],
                                    out_kind,
                                    out_shape,
                                    (x + dx, y + dy),
                                    borders,
                                    &mut grid_transform_steps,
                                    buffer_info,
                                );
                            }
                        }
                    }
                    // Previous decoded
                    let prev_pos = if vertical { (x, y - 1) } else { (x - 1, y) };
                    let prev_borders = if vertical {
                        NeededBorders::TOPBOTTOM
                    } else {
                        NeededBorders::LEFTRIGHT
                    };
                    add_grid_use(
                        ts,
                        *buf_out,
                        out_kind,
                        out_shape,
                        prev_pos,
                        prev_borders,
                        &mut grid_transform_steps,
                        buffer_info,
                    );
                }
            }
            TransformStep::Output { .. } => {
                unreachable!()
            }
        }
    }

    // Write on transform outputs which step produces them.
    for (ts, step) in grid_transform_steps.iter().enumerate() {
        for &(buf, grid) in step.outputs(buffer_info).iter() {
            buffer_info[buf].buffer_grid[grid].produced_by_step = Some(ts);
        }
    }

    // Add "output" transform steps.
    // TODO(veluca): filter this by pipeline_used_channels.
    for (idx, bi) in buffer_info.iter_mut().enumerate() {
        if let Some(chan) = bi.info.output_channel_idx {
            let (shift_x, shift_y) = bi.info.shift.unwrap_or((0, 0));
            let gsx = frame_header.group_dim().shrc(shift_x);
            let gsy = frame_header.group_dim().shrc(shift_y);
            // If the channel has a grid size of Hf groups, then we can just output
            // the entire buffer. Otherwise, we need to copy the region of the image
            // that corresponds to a HF group.
            let grid_dim = match bi.grid_kind {
                ModularGridKind::None => frame_header.size().0.max(frame_header.size().1),
                ModularGridKind::Hf => frame_header.group_dim(),
                ModularGridKind::Lf => frame_header.lf_group_dim(),
            };
            let gtx = grid_dim.shrc(shift_x);
            let gty = grid_dim.shrc(shift_y);

            let group_shape = frame_header.size_groups();
            for y in 0..group_shape.1 {
                let gy = y * gsy / gty;
                let gyo = y * gsy - gy * gty;
                for x in 0..group_shape.0 {
                    let gx = x * gsx / gtx;
                    let gxo = x * gsx - gx * gtx;
                    let grid = gy * bi.grid_shape.0 + gx;
                    let rect = if gxo == 0 && gyo == 0 && gtx == gsx && gty == gsy {
                        None
                    } else {
                        let rect = Rect {
                            origin: (gxo, gyo),
                            size: (gsx, gsy),
                        };
                        Some(rect.clip(bi.buffer_grid[grid].size))
                    };
                    let chans = if chan == 0 && color_channels == 1 {
                        0..=2
                    } else {
                        chan..=chan
                    };
                    for c in chans {
                        bi.buffer_grid[grid]
                            .used_by_transforms_final
                            .push(grid_transform_steps.len());
                        bi.buffer_grid[grid].full_uses_count_final += 1;
                        grid_transform_steps.push(TransformStepChunk {
                            step: TransformStep::Output {
                                buf_in: idx,
                                rect,
                                group: y * frame_header.size_groups().0 + x,
                                channel: c,
                            },
                            grid_pos: (gx, gy),
                            missing_final_deps: 1,
                            missing_deps: AtomicUsize::new(0),
                        });
                    }
                }
            }
        }
    }

    for bi in buffer_info.iter_mut() {
        for grid in bi.buffer_grid.iter_mut() {
            grid.remaining_final_uses = AtomicUsize::new(grid.used_by_transforms_final.len());
        }
    }

    trace!(?grid_transform_steps, ?buffer_info);

    Ok(grid_transform_steps)
}

#[cfg(test)]
mod squeeze_skip_tests {
    use super::squeeze_residual_is_averaged_out;

    #[test]
    fn squeeze_skip_respects_split_axis_and_per_channel_target() {
        // Channel starts at 4:2:0 (1, 1) with target (2, 2) -> shift 2 is averaged out.
        assert!(squeeze_residual_is_averaged_out(
            Some((2, 3)),
            Some((2, 2)),
            true,
        ));
        assert!(squeeze_residual_is_averaged_out(
            Some((3, 2)),
            Some((2, 2)),
            false,
        ));
        // Upsampled extra channel (origin (3, 3), target (3, 3)): shift 4 must NOT be skipped.
        assert!(!squeeze_residual_is_averaged_out(
            Some((4, 3)),
            Some((3, 3)),
            true,
        ));
        // Deeper residual beyond target must remain.
        assert!(!squeeze_residual_is_averaged_out(
            Some((3, 1)),
            Some((2, 2)),
            true,
        ));
    }
}
