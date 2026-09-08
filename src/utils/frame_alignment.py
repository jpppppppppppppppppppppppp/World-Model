"""Approximate object alignment for individual flat-color synthetic frames."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def align_first_frame(frame, own_meta, donor_meta, frame_index, mapping):
    """Move visible object pixels to donor centers; mapping[own_id] = donor_id.

    Legacy metadata lacks geometry, so occluded pixels cannot be recovered.
    Colors are matched to metadata centers by a minimum-cost assignment.
    """
    own, donor = own_meta["objects"], donor_meta["objects"]
    count = len(own)
    if count != len(donor) or sorted(mapping) != list(range(count)):
        raise ValueError(
            "Alignment requires equal object counts and a permutation mapping"
        )
    rgb = frame.permute(1, 2, 0).numpy()
    h, w = rgb.shape[:2]
    colors, counts = np.unique(
        (rgb * 255).round().astype(np.uint8).reshape(-1, 3), axis=0, return_counts=True
    )
    # Flat background is identified from the border, where these synthetic
    # scenes have the most background pixels.
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    border_colors, border_counts = np.unique(
        (border * 255).round().astype(np.uint8), axis=0, return_counts=True
    )
    bg = border_colors[border_counts.argmax()].astype(np.float32) / 255
    palette = [bg]
    for idx in np.argsort(-counts):
        color = colors[idx].astype(np.float32) / 255
        if counts[idx] >= 3 and min(np.linalg.norm(color - p) for p in palette) > 0.20:
            palette.append(color)
        if len(palette) == count + 1:
            break
    if len(palette) != count + 1:
        raise ValueError(
            "Cannot isolate every object from the selected frame; choose a less occluded variant"
        )
    labels = ((rgb[:, :, None] - np.array(palette)[None, None]) ** 2).sum(-1).argmin(-1)
    centers = np.array(
        [[obj["xs"][frame_index], obj["ys"][frame_index]] for obj in own]
    )
    masks = [labels == i + 1 for i in range(count)]
    cost = np.zeros((count, count))
    for j, mask in enumerate(masks):
        y, x = np.nonzero(mask)
        cost[:, j] = (
            ((centers[:, None] - np.stack([x, y], axis=-1)[None]) ** 2).sum(-1).min(-1)
        )
    rows, cols = linear_sum_assignment(cost)
    object_masks = dict(zip(rows.tolist(), cols.tolist()))
    result = torch.tensor(bg).view(3, 1, 1).expand_as(frame).clone()
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    details = []
    for i, obj in enumerate(own):
        target = donor[mapping[i]]
        dx = float(target["xs"][frame_index] - obj["xs"][frame_index])
        dy = float(target["ys"][frame_index] - obj["ys"][frame_index])
        alpha = torch.from_numpy(masks[object_masks[i]]).float().unsqueeze(0)
        grid = torch.stack(
            [2 * (xx - dx + 0.5) / w - 1, 2 * (yy - dy + 0.5) / h - 1], dim=-1
        ).unsqueeze(0)
        sprite = torch.cat([frame * alpha, alpha], dim=0).unsqueeze(0)
        shifted = F.grid_sample(
            sprite, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )[0]
        result = result * (1 - shifted[3:]) + shifted[:3]
        details.append(
            {
                "object": i,
                "donor_object": mapping[i],
                "original_center": centers[i].tolist(),
                "aligned_center": [
                    float(target["xs"][frame_index]),
                    float(target["ys"][frame_index]),
                ],
                "translation": [dx, dy],
                "inferred_color": palette[object_masks[i] + 1].tolist(),
            }
        )
    return result.clamp(0, 1), details
