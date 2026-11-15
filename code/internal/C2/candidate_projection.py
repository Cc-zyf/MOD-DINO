"""Two independent, zero-anchored dense-token interface hypotheses."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from candidate_config import KIND, DEFAULT_STRENGTH


class Conditioner(nn.Module):
    """Local residual conditioner; original subpatch sampling/reweighting stays unchanged."""
    def __init__(self, geometry=False):
        super().__init__()
        if geometry:
            raise ValueError('This repair is subpatch-only, not the geometry candidate')
        self.norm = nn.LayerNorm(384, elementwise_affine=False)
        self.compress = nn.Conv2d(384, 24, 1, bias=False)
        # ABLATION C2: 关闭四象限 descriptor 支路，删除 descriptor_projection。
        self.calibrate = nn.GroupNorm(6, 24, affine=False)
        self.dw3 = nn.Conv2d(24, 24, 3, padding=1, groups=24, bias=False)
        self.dw5 = nn.Conv2d(24, 24, 5, padding=2, groups=24, bias=False)
        self.norm3 = nn.GroupNorm(6, 24, affine=False)
        self.norm5 = nn.GroupNorm(6, 24, affine=False)
        self.local_fuse = nn.Conv2d(48, 24, 1, bias=False)
        self.output_norm = nn.GroupNorm(6, 24, affine=False)
        self.global_context = nn.Sequential(nn.Conv2d(24, 8, 1), nn.GELU(), nn.Conv2d(8, 24, 1))
        self.output = nn.Conv2d(24, 24, 1, bias=False)
        nn.init.zeros_(self.output.weight)
        self.trace_sink = None
        self.collect = False
        self.last_metrics = {}

    def _trace(self, name, before, after):
        if self.trace_sink is not None:
            self.trace_sink('conditioner.' + name, before, after)

    def forward(self, base, descriptor=None):
        if descriptor is None:
            raise ValueError('Four quadrant descriptors are required')
        normalized = self.norm(base.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        compressed = self.compress(normalized)
        u = F.gelu(self.calibrate(compressed))
        # ABLATION C2: 无 descriptor 支路，u0 直接等于 u。
        u0 = u
        self._trace('descriptor_residual', u, u0)
        r3 = F.gelu(self.norm3(self.dw3(u0)))
        r5 = F.gelu(self.norm5(self.dw5(u0)))
        local_update = self.local_fuse(torch.cat((r3, r5), 1))
        residual = u0 + local_update
        self._trace('local_residual_add', u0, residual)
        v = self.output_norm(residual)
        raw_gain = self.global_context(v.mean((2, 3), keepdim=True))
        gain = 1 + .1 * raw_gain.tanh()
        conditioned = v * gain
        self._trace('bounded_global_gain', raw_gain, gain)
        self._trace('global_conditioned_feature', v, conditioned)
        logits = self.output(conditioned)
        if self.collect:
            def spatial_ratio(x):
                return (x - x.mean((2, 3), keepdim=True)).square().mean().sqrt() / x.square().mean().sqrt().clamp_min(1e-12)
            self.last_metrics = {k: x.detach() for k, x in {
                'conditioner_compressed_spatial_ratio': spatial_ratio(compressed),
                'conditioner_u0_spatial_ratio': spatial_ratio(u0),
                'conditioner_residual_spatial_ratio': spatial_ratio(residual),
                'conditioner_head_input_spatial_ratio': spatial_ratio(conditioned),
                'conditioner_logits_spatial_ratio': spatial_ratio(logits),
                'conditioner_head_input_rms': conditioned.square().mean().sqrt(),
                'conditioner_logits_rms': logits.square().mean().sqrt(),
                'conditioner_global_gain_min': gain.amin(),
                'conditioner_global_gain_max': gain.amax(),
                'conditioner_global_gain_mean': gain.mean(),
                'conditioner_global_tanh_saturation': (raw_gain.tanh().abs() > .95).float().mean(),
            }.items()}
        return logits


class CandidateProjection(nn.Conv2d):
    def __init__(self, original, strength=DEFAULT_STRENGTH):
        if (original.in_channels, original.out_channels, original.kernel_size, original.stride,
                original.padding, original.groups) != (3, 384, (16, 16), (8, 8), (4, 4), 1):
            raise ValueError('Requires original 3->384 k16/s8/p4 dense projection')
        maximum = 2.0 if KIND == 'geometry' else .25
        if not math.isfinite(strength) or not 0 <= strength <= maximum:
            raise ValueError(f'strength must be finite, 0..{maximum}')
        super().__init__(3, 384, 16, 8, 4, bias=original.bias is not None,
                         device=original.weight.device, dtype=original.weight.dtype)
        with torch.no_grad():
            self.weight.copy_(original.weight)
            if self.bias is not None:
                self.bias.copy_(original.bias)
        self.register_buffer('strength', self.weight.new_tensor(strength))
        self.conditioner = Conditioner(KIND == 'geometry').to(self.weight)
        self.eval_mode = 'on'
        self.collect = False
        self.last_metrics = {}
        self.trace_sink = None

    @property
    def probe_modes(self):
        return (['translation_only', 'scale_only', 'spatial_mean'] if KIND == 'geometry'
                else ['spatial_mean', 'permuted'])

    def set_mode(self, mode):
        if mode not in ['on', 'base'] + self.probe_modes:
            raise ValueError(f'Unsupported {KIND} mode {mode}')
        if self.training and mode != 'on':
            raise RuntimeError('Mechanism interventions are eval-only')
        self.eval_mode = mode

    def reset_diagnostics(self):
        self.collect = True
        self.last_metrics = {}

    def _event(self, name, x, y):
        if self.trace_sink is not None:
            self.trace_sink(name, x, y)

    def _metric(self, **values):
        if self.collect:
            self.last_metrics.update({k: v.detach() if torch.is_tensor(v) else self.weight.new_tensor(v)
                                      for k, v in values.items()})

    def _sample(self, x, geometry, height, width):
        # Padded-image pixel coordinates; zeros outside reproduce the original padding semantics.
        b = x.shape[0]
        padded = F.pad(x, (4, 4, 4, 4))
        k = torch.arange(16, device=x.device, dtype=x.dtype) - 7.5
        cy = torch.arange(height, device=x.device, dtype=x.dtype) * 8 + 7.5
        cx = torch.arange(width, device=x.device, dtype=x.dtype) * 8 + 7.5
        dx, dy, sx, sy = geometry.unbind(1)
        gx = cx[None, None, :, None, None] + dx[..., None, None] + (1 + sx[..., None, None]) * k[None, None, None, None, :]
        gy = cy[None, :, None, None, None] + dy[..., None, None] + (1 + sy[..., None, None]) * k[None, None, None, :, None]
        gx = gx.expand(b, height, width, 16, 16)
        gy = gy.expand(b, height, width, 16, 16)
        outside = ((gx < 4) | (gx > x.shape[-1] + 3) | (gy < 4) | (gy > x.shape[-2] + 3))
        grid = torch.stack((2 * gx / (padded.shape[-1] - 1) - 1,
                            2 * gy / (padded.shape[-2] - 1) - 1), -1)
        grid = grid.permute(0, 1, 3, 2, 4, 5).reshape(b, height * 16, width * 16, 2)
        sampled = F.grid_sample(padded, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        self._event('geometry_raw_pixel_sampling', x, sampled)
        patches = sampled.reshape(b, 3, height, 16, width, 16).permute(0, 2, 4, 1, 3, 5).reshape(b, height * width, 768)
        projected = F.linear(patches, self.weight.flatten(1), None).transpose(1, 2).reshape(b, 384, height, width)
        return projected, outside.float().mean()

    def _quadrants(self, x, height, width):
        padded = F.pad(x, (4, 4, 4, 4))
        values = []
        for index, (dy, dx) in enumerate(((0, 0), (0, 8), (8, 0), (8, 8))):
            # Weight views share the original Parameter; never register independent expert kernels.
            q = F.conv2d(padded, self.weight[:, :, dy:dy + 8, dx:dx + 8], None, stride=8)
            q = q[:, :, dy // 8:dy // 8 + height, dx // 8:dx // 8 + width]
            self._event(f'quadrant_{index}', x, q)
            values.append(q)
        return torch.stack(values, 1)

    def forward(self, x):
        base = F.conv2d(x, self.weight, self.bias, stride=8, padding=4)
        self._event('pretrained_projection', x, base)
        if self.eval_mode == 'base':
            return base
        b, _, height, width = base.shape
        if KIND == 'geometry':
            logits = self.conditioner(base)
            bounded = logits.tanh()
            limits = self.weight.new_tensor([float(self.strength), float(self.strength), .1, .1]).view(1, 4, 1, 1)
            geometry = bounded * limits
            if self.eval_mode == 'translation_only':
                geometry = geometry * geometry.new_tensor([1, 1, 0, 0]).view(1, 4, 1, 1)
            elif self.eval_mode == 'scale_only':
                geometry = geometry * geometry.new_tensor([0, 0, 1, 1]).view(1, 4, 1, 1)
            elif self.eval_mode == 'spatial_mean':
                geometry = geometry.mean((2, 3), keepdim=True).expand_as(geometry)
            self._event('bounded_geometry', logits, geometry)
            sampled, outside = self._sample(x, geometry, height, width)
            reference, nominal_outside = self._sample(x, torch.zeros_like(geometry), height, width)
            delta = sampled - reference
            self._event('geometry_shared_projection', reference, sampled)
            self._metric(geometry_logit_absmax=logits.abs().max(),
                         geometry_saturation_fraction=(bounded.abs() > .95).float().mean(),
                         outside_original_fraction=outside, nominal_outside_fraction=nominal_outside,
                         sampled_reference_error_rms=(reference + (self.bias.view(1, -1, 1, 1) if self.bias is not None else 0) - base).square().mean().sqrt())
            for i, name in enumerate(('dx', 'dy', 'sx_delta', 'sy_delta')):
                v = geometry[:, i]
                self._metric(**{name + '_mean': v.mean(), name + '_abs_mean': v.abs().mean(),
                    name + '_absmax': v.abs().max(), name + '_spatial_std': v.flatten(1).std(1, unbiased=False).mean(),
                    name + '_image_mean': v.mean((1, 2)).mean(),
                    name + '_image_mean_square': v.mean((1, 2)).square().mean()})
                if self.collect:
                    quantiles = torch.quantile(v.detach().float(), v.new_tensor([.05, .5, .95], dtype=torch.float32))
                    self._metric(**{name + f'_p{q}': t for q, t in zip(('05', '50', '95'), quantiles)})
        elif KIND == 'subpatch':
            regions = self._quadrants(x, height, width)
            # Stable zero response: sqrt(eps+energy)-sqrt(eps), no undefined sqrt derivative.
            energy = (regions.square().mean(2) + 1e-8).sqrt() - 1e-4
            descriptor = energy / energy.sum(1, keepdim=True).clamp_min(1e-8)
            self.conditioner.collect = self.collect
            self.conditioner.trace_sink = self.trace_sink
            logits = self.conditioner(base, descriptor).reshape(b, 4, 6, height, width)
            if self.collect:
                self.last_metrics.update(self.conditioner.last_metrics)
            t = logits.tanh()
            coefficients = self.strength / 2 * (t - t.mean(1, keepdim=True))
            if self.eval_mode == 'spatial_mean':
                coefficients = coefficients.mean((3, 4), keepdim=True).expand_as(coefficients)
            elif self.eval_mode == 'permuted':
                # Fixed one-cell translation; no RNG consumption and no validation-target access.
                coefficients = coefficients.roll((1, 1), dims=(-2, -1))
            contrast = regions - regions.mean(1, keepdim=True)
            self._event('subpatch_contrast', regions.flatten(1, 2), contrast.flatten(1, 2))
            self._event('bounded_contribution_coefficients', logits.flatten(1, 2), coefficients.flatten(1, 2))
            delta = (coefficients[:, :, :, None] * contrast.reshape(b, 4, 6, 64, height, width)).sum(1).reshape_as(base)
            self._metric(coefficient_abs_mean=coefficients.abs().mean(), coefficient_absmax=coefficients.abs().max(),
                         coefficient_sum_error=coefficients.sum(1).abs().max(),
                         coefficient_spatial_std=coefficients.flatten(3).std(3, unbiased=False).mean(),
                         coefficient_saturation_fraction=(t.abs() > .95).float().mean(),
                         coefficient_logit_absmax=logits.abs().max(),
                         quadrant_reconstruction_error=(regions.sum(1) + (self.bias.view(1, -1, 1, 1) if self.bias is not None else 0) - base).abs().max(),
                         contrast_relative_rms=contrast.square().mean().sqrt() / base.square().mean().sqrt().clamp_min(1e-12))
            for q in range(4):
                for g in range(6):
                    v = coefficients[:, q, g]
                    self._metric(**{f'a{q}_g{g}_mean': v.mean(), f'a{q}_g{g}_spatial_std': v.flatten(1).std(1, unbiased=False).mean(),
                        f'a{q}_g{g}_image_mean': v.mean((1, 2)).mean(),
                        f'a{q}_g{g}_image_mean_square': v.mean((1, 2)).square().mean()})
            if self.collect:
                for q in range(4):
                    self._metric(**{f'quadrant{q}_rms': regions[:, q].square().mean().sqrt()})
                for q in range(4):
                    for r in range(q + 1, 4):
                        self._metric(**{f'quadrant_cosine_{q}_{r}': F.cosine_similarity(regions[:, q].flatten(1), regions[:, r].flatten(1), dim=1).mean()})
                qs = torch.quantile(coefficients.detach().float(), coefficients.new_tensor([.05, .5, .95], dtype=torch.float32))
                self._metric(**{f'coefficient_p{q}': v for q, v in zip(('05', '50', '95'), qs)})
        else:
            raise ValueError(KIND)
        self._event('interface_correction', base, delta)
        self._metric(relative_delta_rms=delta.square().mean().sqrt() / base.square().mean().sqrt().clamp_min(1e-12),
                     delta_channel_mean_rms=delta.mean(1).square().mean().sqrt(),
                     delta_centered_rms=(delta - delta.mean(1, keepdim=True)).square().mean().sqrt(),
                     delta_base_cosine=F.cosine_similarity(delta.flatten(1), base.flatten(1), dim=1).mean())
        return base + delta

    def diagnostics(self, stop=False):
        if stop:
            self.collect = False
        return {'kind': KIND, 'mode': self.eval_mode, 'scope': 'last forward; image-mean moments aggregated over complete val',
                'strength': float(self.strength), **{k: float(v.float().cpu()) for k, v in self.last_metrics.items()}}


def install_candidate(model, strength=DEFAULT_STRENGTH):
    old = model.backbone.patch_embed.proj
    devices = [old.weight.device.index] if old.weight.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        new = CandidateProjection(old, strength)
    model.backbone.patch_embed.proj = new
    return new
