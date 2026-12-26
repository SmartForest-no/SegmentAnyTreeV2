"""Fast window inference, used by satv2-mini (InferenceSettings.fast).

Same candidates and semantic votes as pipeline.window_candidates, computed with less work:
  * windows are batched into one backbone pass up to `batch_voxels` voxels (PTv3 pads every sample separately, so a
    batch gives the same features as single windows);
  * bf16 autocast, with the sparse convolutions in fp32;
  * the farthest-point seeds are drawn from a random subset of `fps_cap` tree voxels;
  * the instance decoder attends to a random subset of `decoder_voxels` tree voxels; the final masks use all voxels;
  * candidate extraction runs in a worker thread while the GPU computes the next batch.
The random subsets make repeated runs differ slightly, like the non-deterministic GPU operations already do.
"""
from __future__ import annotations

import contextlib
import math
import queue
import threading
import types
from typing import List, Tuple

import numpy as np
import torch

from segmentanytreev2.pipeline import InferenceSettings, rotate_xy
from segmentanytreev2.postprocess import WindowCandidates, extract_window_candidates
from segmentanytreev2.voxel import VoxelScene, window_members


# ------------------------------------------------------------------------------------------------ model changes
def _patch_spconv_dtype():
    """spconv needs features and weights of one dtype; under autocast the features arrive in bf16, so cast them."""
    from spconv.pytorch.conv import SparseConvolution
    if getattr(SparseConvolution.forward, "_satv2_cast", False):
        return
    inner = SparseConvolution.forward

    def forward(self, input, *a, **k):
        if input.features.dtype != self.weight.dtype:
            input = input.replace_feature(input.features.to(self.weight.dtype))
        return inner(self, input, *a, **k)

    forward._satv2_cast = True
    SparseConvolution.forward = forward


@contextlib.contextmanager
def _subsampled_fps(cap: int):
    """Within this context torch_cluster.fps works on a random subset of at most `cap` points (one sample only)."""
    import torch_cluster
    inner = torch_cluster.fps

    def fps(src, batch=None, ratio=0.5, *a, **k):
        n = src.shape[0]
        if n <= cap or (batch is not None and int(batch.max()) > 0):
            return inner(src, batch, ratio, *a, **k)
        want = int(math.ceil(ratio * n))
        sub = torch.randperm(n, device=src.device)[:cap].sort().values
        return sub[inner(src[sub], None if batch is None else batch[sub], min(1.0, want / cap), *a, **k)]

    torch_cluster.fps = fps
    try:
        yield
    finally:
        torch_cluster.fps = inner


def _subset_decoder(decoder, cap: int):
    """Let this decoder compute its attention and intermediate masks on one random subset of at most `cap` voxels."""
    full = type(decoder)._forward_single_instance

    def forward(self, mem_attn, mask_feats, tree_mask_full=None, isa_query_features=None, debug_epoch=None,
                sample_idx=0):
        if self.training or isa_query_features is None or not self.inst_use_attn_mask:
            return full(self, mem_attn, mask_feats, tree_mask_full, isa_query_features, debug_epoch, sample_idx)
        n = mask_feats.shape[0]
        mem_s, feats_s = mem_attn, mask_feats
        if n > cap:
            idx = torch.randperm(n, device=mask_feats.device)[:cap]
            mem_s, feats_s = mem_attn[:, idx], mask_feats[idx]

        def attention_mask(q):
            m = torch.matmul(self.inst_mask_proj(q), feats_s.transpose(0, 1)) < 0      # sigmoid < 0.5
            m[m.all(-1)] = False
            return m

        q = isa_query_features.unsqueeze(0)
        mask = attention_mask(self.inst_q_norm(q.squeeze(0)))
        for i, block in enumerate(self.inst_blocks):
            q = block(q, mem_s, attn_mask=mask)
            if i < len(self.inst_blocks) - 1:
                mask = attention_mask(self.inst_q_norm(q.squeeze(0)))
        q = self.inst_q_norm(q.squeeze(0))
        masks_tree = torch.matmul(self.inst_mask_proj(q), mask_feats.transpose(0, 1))
        masks = masks_tree
        if tree_mask_full is not None:
            masks = masks_tree.new_full((q.size(0), int(tree_mask_full.size(0))), -100.0)
            masks[:, tree_mask_full.nonzero(as_tuple=False).squeeze(-1)] = masks_tree
        out = {"inst_masks": masks, "inst_logits": self.inst_cls_head(q)}
        if self.use_score_head and self.inst_score is not None:
            out["inst_scores"] = self.inst_score(self._score_input(q, masks_tree, mask_feats))
        return out, []

    decoder._forward_single_instance = types.MethodType(forward, decoder)


# ------------------------------------------------------------------------------------------------ network passes
def _backbone(model, coords: List[np.ndarray], grid: float):
    """One backbone pass over several windows. Returns the features and the coordinates of every window."""
    from pointcept.models.utils.structure import Point
    cs = [torch.from_numpy(c).cuda(non_blocking=True) for c in coords]
    gs = [torch.div(c - c.min(0)[0], grid, rounding_mode="floor").int() for c in cs]
    sizes = [c.shape[0] for c in cs]
    coord = torch.cat(cs)
    point = model.backbone(Point({"coord": coord, "grid_coord": torch.cat(gs), "feat": coord,
                                  "offset": torch.tensor(np.cumsum(sizes), device="cuda")}))
    feat, _ = model._stitch_feats(point)
    return torch.split(feat, sizes), cs


def _heads(model, feat, coord):
    """Semantic head, tree filter, query seeding and instance decoder of one window (as model.predict)."""
    seg_logits = model.seg_head(feat)
    offset = torch.tensor([feat.shape[0]], device=feat.device)
    tree_masks = model._make_tree_masks_list(seg_logits, offset, None)
    queries = None
    if model.enable_isa and model.embed_head is not None:
        queries, _ = model._get_isa_queries([feat], [model.embed_head(feat)], tree_masks, inst_list=None,
                                            data_dict={"coord": coord, "offset": offset})
    dec = model.decoder([feat], tree_masks=tree_masks, isa_query_features=queries, debug_epoch=None)
    if dec.get("inst_scores") is not None:
        score = dec["inst_scores"][0].squeeze(-1).float().sigmoid()
    else:
        score = dec["inst_logits"][0].float().softmax(-1)[:, 1]
    return seg_logits.float(), dec["inst_masks"][0].float(), score


def _batches(windows, budget: int):
    batch, n = [], 0
    for w in windows:
        if batch and n + w[1].size > budget:
            yield batch
            batch, n = [], 0
        batch.append(w)
        n += w[1].size
    if batch:
        yield batch


def window_candidates_fast(model, vs: VoxelScene, s: InferenceSettings, centers: np.ndarray
                           ) -> Tuple[List[WindowCandidates], np.ndarray, int]:
    """Drop-in for pipeline.window_candidates: candidates, summed semantic probabilities (V, 3), number of windows."""
    _patch_spconv_dtype()
    _subset_decoder(model.decoder, s.decoder_voxels)
    rng = np.random.default_rng(0)
    windows = []                                   # (window id, voxel indices, coordinates, centre, rotation)
    for wi, (c, m) in enumerate(zip(centers, window_members(vs.coord[:, :2], centers, s.radius))):
        if m.size == 0:
            continue
        if m.size > s.max_voxels:
            m = np.sort(rng.choice(m, s.max_voxels, replace=False))
        windows += [(wi * 100 + int(rot // 1) % 100, m, c, rot) for rot in s.tta_rot]

    sem_acc = np.zeros((vs.coord.shape[0], 3), dtype=np.float32)
    cands: List[WindowCandidates] = []
    errors: List[Exception] = []
    todo: queue.Queue = queue.Queue(maxsize=6)

    def extract():
        while (item := todo.get()) is not None:
            if errors:
                continue                           # keep draining, so that the main thread never blocks
            try:
                wid, m, local, center_local, seg_logits, mask_logits, scores = item
                sem_acc[m] += torch.softmax(seg_logits, -1).cpu().numpy()
                cands.append(extract_window_candidates(
                    wid, m, local, center_local, s.radius, mask_logits, scores, seg_logits.argmax(-1).cpu().numpy(),
                    vs.counts[m], score_min=s.score_min, nms_iou=s.nms_iou, mask_thr=s.mask_thr,
                    boundary_margin=s.boundary_margin))
            except Exception as e:  # noqa: BLE001 - raised again in the main thread
                errors.append(e)

    worker = threading.Thread(target=extract, daemon=True)
    worker.start()
    try:
        with torch.no_grad(), _subsampled_fps(s.fps_cap), \
                torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=s.amp != "fp32"):
            for batch in _batches(windows, s.batch_voxels):
                local, center_local = [], []
                for _, m, c, _ in batch:           # xy bounding-box midpoint at the origin, lowest point at z = 0
                    xyz = vs.coord[m].copy()
                    mn, mx = xyz.min(0), xyz.max(0)
                    shift = np.array([(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, mn[2]], dtype=np.float32)
                    local.append((xyz - shift).astype(np.float32))
                    center_local.append((c - shift[:2]).astype(np.float32))
                feats, coords = _backbone(model, [rotate_xy(x, w[3]) for x, w in zip(local, batch)], s.grid)
                for k, (wid, m, _, _) in enumerate(batch):
                    todo.put((wid, m, local[k], center_local[k], *_heads(model, feats[k], coords[k])))
                if errors:
                    break
    finally:
        todo.put(None)
        worker.join()
    if errors:
        raise errors[0]
    cands.sort(key=lambda w: w.window_id)
    return cands, sem_acc, len(windows)
