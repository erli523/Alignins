"""Coordinate MAD clipping after native AlphaGuard detection."""
import logging

import torch
from ramp_ag_zmean_core import RAMPAGAlphaZero, model_vector, utils


class RAMPMADClip(RAMPAGAlphaZero):
    @torch.no_grad()
    def aggregate(self, model, updates, data_sizes, round_number):
        ids = list(updates)
        matrix = torch.stack([updates[cid].detach() for cid in ids])
        self._current_client_ids = ids
        reference, _, reference_details = self.build_reference(updates)
        alpha = self._alphaguard_stage2(matrix, reference)
        self._alphaguard_stage3(matrix, alpha)
        del alpha
        detection = self.last_detection
        flagged = detection["removed_indices"]
        clean = detection["remaining_indices"]
        detected_ids = [ids[i] for i in flagged.tolist()]
        reference_ids = [ids[i] for i in clean.tolist()]
        selected_count = 0
        retention = None
        clip_ratio = None
        magnitude = None
        layer_ratios = {}
        client_stats = {}
        delta = matrix.mean(dim=0)
        if detected_ids:
            if not reference_ids:
                raise ValueError("MAD clipping requires at least one undetected update")
            candidates = matrix[clean]
            center = torch.empty_like(matrix[0])
            mad = torch.empty_like(center)
            # Bound temporary memory and stay below torch.quantile's tensor size limit.
            for start in range(0, self.dimension, 262144):
                region = slice(start, start + 262144)
                values = candidates[:, region].contiguous()
                center[region] = torch.quantile(values, 0.5, dim=0)
                mad[region] = torch.quantile((values - center[region]).abs(), 0.5, dim=0)
            del candidates
            radius = self.args.kappa * (1.4826 * mad + self.args.clip_epsilon)
            raw = matrix[flagged]
            residual = raw - center
            corrected = center + residual.clamp(min=-radius, max=radius)
            changed = residual.abs() > radius
            clipped = torch.where(changed, corrected, raw)
            sign_flips = [0] * len(detected_ids)
            zero_center_changes = [0] * len(detected_ids)
            if getattr(self.args, "align_median_sign", False):
                center_sign = center.sign()
                clipped_sign = clipped.sign()
                sign_flips = ((clipped_sign * center_sign) < 0).sum(dim=1).tolist()
                zero_center_changes = ((center_sign == 0) & (clipped_sign != 0)).sum(dim=1).tolist()
                clipped = clipped.abs() * center_sign
            selected_count = int(changed.sum())
            clip_ratio = selected_count / changed.numel()
            before_norm = raw.norm(dim=1)
            after_norm = clipped.norm(dim=1)
            distances = (clipped - raw).norm(dim=1)
            retention = float(after_norm.sum() / (before_norm.sum() + 1e-12))
            magnitude = float(distances.mean())
            delta = (matrix[clean].sum(dim=0) + clipped.sum(dim=0)) / len(ids)
            for layer in self.layout:
                start, count = layer["start"], layer["numel"]
                layer_ratios[layer["name"]] = float(changed[:, start:start + count].float().mean())
            center_norm = center.norm()
            before_denominator = before_norm * center_norm
            after_denominator = after_norm * center_norm
            before_cosine = ((raw @ center) / before_denominator.clamp_min(torch.finfo(raw.dtype).tiny)).clamp(-1, 1)
            after_cosine = ((clipped @ center) / after_denominator.clamp_min(torch.finfo(raw.dtype).tiny)).clamp(-1, 1)
            has_reference = bool(center_norm > 0)
            for cid, distance, before, after, before_sim, after_sim, flips, zeroed in zip(
                detected_ids, distances.tolist(), before_norm.tolist(), after_norm.tolist(),
                before_cosine.tolist(), after_cosine.tolist(), sign_flips, zero_center_changes,
            ):
                values = dict(
                    clipping_magnitude=distance, norm_before=before, norm_after=after,
                    cosine_to_clip_center_before=before_sim if has_reference and before > 0 else None,
                    cosine_to_clip_center_after=after_sim if has_reference and after > 0 else None,
                )
                if getattr(self.args, "align_median_sign", False):
                    values.update(sign_flipped_coordinates=flips, zero_center_coordinates_changed=zeroed)
                    logging.info("Global %d | detected_client=%d | sign_flipped=%d | zero_center_changed=%d",
                                 round_number, cid, flips, zeroed)
                client_stats[str(cid)] = values
                logging.info(
                    "Global %d | detected_client=%d | cosine_to_clip_center_before=%s | "
                    "cosine_to_clip_center_after=%s",
                    round_number, cid, values["cosine_to_clip_center_before"],
                    values["cosine_to_clip_center_after"],
                )
        if not bool(torch.isfinite(delta).all()):
            raise ValueError("Non-finite MAD aggregate")
        current = model_vector(model)
        utils.vector_to_model((current + self.args.server_lr * delta).float(), model)
        logging.info(
            "Global %d | detected=%s | clipping_reference=%s | detection_reference=%s | "
            "equal_weight=%.6f | clipped_ratio=%s | retention=%s | mean_clip_l2=%s",
            round_number, detected_ids, reference_ids, reference_details["reference_clients"],
            1 / len(ids), clip_ratio, retention, magnitude,
        )
        return dict(
            selected_coordinates=selected_count,
            aggregate_delta_l2=float(delta.norm()) * self.args.server_lr,
            clipped_coordinate_ratio=clip_ratio,
            update_retention_ratio=retention,
            clipping_magnitude=magnitude,
            layer_clipping_ratios=layer_ratios,
            client_clipping=client_stats,
            detected_clients=detected_ids,
        )
