# live_tracker.py  -- tracking + identity logic for live cameras
import threading
import numpy as np
from scipy.optimize import linear_sum_assignment
from utils import calculate_iou


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class GlobalIdentities:
    """One shared 'address book' for all cameras: one look-alike vector per person per camera."""

    def __init__(self, config):
        self.cfg = config
        self.lock = threading.RLock()
        self.protos = {}        # gid -> {camera_id: unit vector}
        self.redirect = {}      # merged gid -> surviving gid
        self.together = set()   # pairs of IDs seen at the same moment in the same camera
        self.next_id = 1

    def resolve(self, gid):
        while gid in self.redirect:
            gid = self.redirect[gid]
        return gid

    def match_or_create(self, vec, camera_id, exclude=()):
        """Find the best known person (or reserve a new ID) in ONE uninterruptible step."""
        with self.lock:
            exclude = {self.resolve(g) for g in exclude}
            best_gid, best_score, best_sim = None, -1.0, 0.0
            for gid, cams in self.protos.items():
                if gid in exclude:
                    continue
                for cam, p in cams.items():
                    sim = float(np.dot(vec, p))
                    need = self.cfg.feature_match_threshold - (0 if cam == camera_id else self.cfg.cross_camera_drop)
                    if sim - need > best_score:
                        best_gid, best_score, best_sim = gid, sim - need, sim
            if best_gid is not None and best_score >= 0:
                return best_gid, best_sim
            gid = self.next_id
            self.next_id += 1
            self.protos[gid] = {}
            return gid, best_sim

    def scores(self, vec, camera_id):
        """{gid: score} where score >= 0 means 'good enough to be that person' (same rule as assigning)."""
        with self.lock:
            out = {}
            for g, cams in self.protos.items():
                if g in self.redirect:
                    continue
                for cam, p in cams.items():
                    need = self.cfg.feature_match_threshold - (0 if cam == camera_id else self.cfg.cross_camera_drop)
                    sc = float(np.dot(vec, p)) - need
                    if g not in out or sc > out[g]:
                        out[g] = sc
            return out

    def assign_many(self, vecs, camera_id, exclude=()):
        """Give IDs to several new people SEEN AT THE SAME TIME in one camera, jointly:
        the best overall pairing wins, so one person cannot grab another person's ID just
        because they were processed first. Returns [(gid, similarity, note), ...]."""
        with self.lock:
            exclude = {self.resolve(g) for g in exclude}
            gids = [g for g in self.protos if g not in exclude and self.protos[g]]
            n = len(vecs)
            score = np.full((n, max(1, len(gids))), -9.0)
            sims = np.zeros((n, max(1, len(gids))))
            for i, v in enumerate(vecs):
                for j, g in enumerate(gids):
                    for cam, p in self.protos[g].items():
                        sim = float(np.dot(v, p))
                        need = self.cfg.feature_match_threshold - (0 if cam == camera_id else self.cfg.cross_camera_drop)
                        if sim - need > score[i, j]:
                            score[i, j], sims[i, j] = sim - need, sim
            out = [None] * n
            if gids:
                rows, cols = linear_sum_assignment(-score)
                for r, c in zip(rows, cols):
                    if score[r, c] >= 0:
                        out[r] = (gids[c], float(sims[r, c]))
            report = []
            for i in range(n):
                row = {gids[j]: round(float(sims[i, j]), 2) for j in range(len(gids))}
                if out[i] is None:
                    gid = self.next_id
                    self.next_id += 1
                    self.protos[gid] = {}
                    out[i] = (gid, float(sims[i].max()) if gids else 0.0)
                report.append((out[i][0], out[i][1], row))
            return report

    def update(self, gid, camera_id, vec):
        with self.lock:
            gid = self.resolve(gid)
            cams = self.protos.setdefault(gid, {})
            cams[camera_id] = _unit(0.85 * cams[camera_id] + 0.15 * vec) if camera_id in cams else vec.copy()

    def note_together(self, gids):
        with self.lock:
            gids = sorted({self.resolve(g) for g in gids})
            for i in range(len(gids)):
                for j in range(i + 1, len(gids)):
                    self.together.add((gids[i], gids[j]))

    def try_merge(self):
        """Two IDs that were NEVER seen together but look almost identical = one fragmented person."""
        with self.lock:
            gids = sorted(g for g in self.protos if g not in self.redirect and self.protos[g])
            for i in range(len(gids)):
                for j in range(i + 1, len(gids)):
                    a, b = gids[i], gids[j]
                    if a in self.redirect or b in self.redirect:
                        continue
                    pair = tuple(sorted((a, b)))
                    if pair in self.together:
                        continue
                    best = max(
                        float(np.dot(pa, pb)) - (0 if ca == cb else self.cfg.cross_camera_drop)
                        for ca, pa in self.protos[a].items() for cb, pb in self.protos[b].items()
                    )
                    if best >= self.cfg.feature_match_threshold + self.cfg.merge_extra:
                        for cam, p in self.protos[b].items():
                            self.protos[a][cam] = _unit(self.protos[a][cam] + p) if cam in self.protos[a] else p
                        self.redirect[b] = a
                        self.together = {
                            tuple(sorted((a if x == b else x, a if y == b else y))) for x, y in self.together
                        }
                        print(f"[merge] ID {b} was the same person as ID {a}")


class Track:
    def __init__(self, tid, bbox, feat, frame_id):
        self.tid = tid
        self.bbox = np.array(bbox, dtype=np.float32)
        self.vel = np.zeros(4, dtype=np.float32)
        self.feat = feat.copy() if feat is not None else None
        self.gid = None
        self.hits = 1
        self.missed = 0
        self.seen_frame = frame_id
        self.origin = self._center(self.bbox)
        self.moved = False
        self.conf_sum = 0.0
        self.ready_wait = 0
        self.mismatch = 0

    @staticmethod
    def _center(b):
        return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], dtype=np.float32)


class LiveTracker:
    def __init__(self, config, identities, camera_id):
        self.cfg = config
        self.ids = identities
        self.cam = camera_id
        self.tracks = []
        self.next_tid = 1
        self.frame_count = 0

    # ---------- helpers ----------
    def _predicted(self, t):
        return t.bbox + t.vel * min(t.missed + 1, 8)

    @staticmethod
    def _overlap_frac(a, b):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
        return inter / area

    def _good_new_person(self, d, frame_h):
        x1, y1, x2, y2 = d['bbox']
        h, w = y2 - y1, x2 - x1
        return (d['conf'] >= self.cfg.new_track_conf
                and h >= self.cfg.min_height_frac * frame_h
                and h / max(w, 1) >= self.cfg.min_aspect)

    def _recheck_identity(self, t, d):
        """If a clear view of this person keeps looking MORE like another known ID than like the
        ID they carry (e.g. two people crossed and the labels swapped), fix the label."""
        sc = self.ids.scores(d['feat'], self.cam)
        own_gid = self.ids.resolve(t.gid)
        own = sc.get(own_gid, -9.0)
        best_gid, best = max(sc.items(), key=lambda kv: kv[1]) if sc else (own_gid, own)
        if best_gid != own_gid and best >= 0 and best - own >= self.cfg.swap_margin:
            t.mismatch += 1
        else:
            t.mismatch = 0
            return
        if t.mismatch < 3:
            return
        t.mismatch = 0
        other = next((o for o in self.tracks if o is not t and o.gid is not None
                      and self.ids.resolve(o.gid) == best_gid and o.missed == 0), None)
        if other is not None:
            other.gid, t.gid = t.gid, best_gid        # the two people swapped labels: swap back
            print(f"Camera {self.cam}: [fix] IDs {own_gid} and {best_gid} were swapped - corrected")
        else:
            t.gid = best_gid
            print(f"Camera {self.cam}: [fix] this person was wrongly labelled ID {own_gid}; now ID {best_gid}")

    # ---------- main step ----------
    def update(self, dets, frame_id, frame_shape):
        cfg = self.cfg
        frame_h, frame_w = frame_shape[:2]
        self.frame_count += 1

        # 1) which detections are partly hidden behind / in front of another person?
        for i, d in enumerate(dets):
            d['occluded'] = any(self._overlap_frac(d['bbox'], o['bbox']) > 0.15
                                for j, o in enumerate(dets) if j != i)
            x1, y1, x2, y2 = d['bbox']
            d['edge'] = x1 < 3 or y1 < 3 or x2 > frame_w - 3 or y2 > frame_h - 3
            d['clean'] = (not d['occluded'] and not d['edge'] and d['conf'] >= cfg.new_track_conf
                          and d['feat'] is not None)

        # 2) match existing tracks (even ones that disappeared a while ago) to detections
        T, D = len(self.tracks), len(dets)
        matches = {}
        if T and D:
            score = np.full((T, D), -1.0)
            for ti, t in enumerate(self.tracks):
                pred = self._predicted(t)
                for di, d in enumerate(dets):
                    iou = calculate_iou(list(pred), d['bbox'])
                    have_app = t.feat is not None and d['feat'] is not None
                    sim = float(np.dot(t.feat, d['feat'])) if have_app else 0.0
                    if d['occluded'] or not have_app:
                        s = 0.8 * iou + 0.2 * sim if have_app else iou
                        ok = iou >= 0.1
                    else:
                        # clear view of both: trust WHO they look like more than WHERE they are
                        s = 0.3 * iou + 0.7 * sim
                        ok = iou >= 0.1 or (t.missed > 0 and sim >= cfg.relink_similarity)
                        if sim < cfg.min_link_similarity:
                            ok = False      # looks like a different person: never glue this box to this track
                    if ok and s >= 0.25:
                        score[ti, di] = s
            rows, cols = linear_sum_assignment(-score)
            for r, c in zip(rows, cols):
                if score[r, c] > 0:
                    matches[c] = r

        # 3) update matched tracks
        matched_tracks = set()
        for di, ti in matches.items():
            t, d = self.tracks[ti], dets[di]
            new_box = np.array(d['bbox'], dtype=np.float32)
            t.vel = 0.7 * t.vel + 0.3 * (new_box - t.bbox) / max(1, t.missed + 1)
            t.bbox = new_box
            t.hits += 1
            t.conf_sum += d['conf']
            if np.linalg.norm(t._center(t.bbox) - t.origin) > 0.08 * (t.bbox[3] - t.bbox[1]):
                t.moved = True
            t.missed = 0
            t.seen_frame = frame_id
            matched_tracks.add(ti)
            if d['clean'] and t.gid is not None:
                self._recheck_identity(t, d)
            if d['clean']:     # only learn the person's look from clean, unobstructed views
                t.feat = d['feat'].copy() if t.feat is None else _unit(0.8 * t.feat + 0.2 * d['feat'])
                if t.gid is not None and t.hits % 3 == 0:
                    self.ids.update(t.gid, self.cam, t.feat)

        # 4) new tentative tracks (strict quality gate)
        for di, d in enumerate(dets):
            if di in matches:
                continue
            if self._good_new_person(d, frame_h) and d['feat'] is not None:
                t = Track(self.next_tid, d['bbox'], d['feat'] if d['clean'] else None, frame_id)
                t.conf_sum = d['conf']
                self.next_tid += 1
                self.tracks.append(t)
                matches[di] = len(self.tracks) - 1
                matched_tracks.add(len(self.tracks) - 1)

        # 5) unmatched tracks age; forget very old ones
        survivors = []
        for ti, t in enumerate(self.tracks):
            if ti not in matched_tracks:
                t.missed += 1
            limit = cfg.lost_keep_frames if t.gid is not None else 8
            if t.missed <= limit:
                survivors.append(t)
        self.tracks = survivors
        # 6) confirm tentative tracks -> give them an ID (jointly, one-to-one inside this camera)
        ready = [t for t in self.tracks
                 if t.gid is None and t.hits >= cfg.confirm_hits and t.feat is not None and t.missed == 0
                 and (t.moved or t.conf_sum / t.hits >= cfg.static_min_conf)]
        # someone else is still being checked? wait a little so both are decided TOGETHER
        still_checking = [t for t in self.tracks if t.gid is None and t.missed == 0 and t not in ready
                          and t.hits < cfg.confirm_hits]
        for t in ready:
            t.ready_wait += 1
        if ready and still_checking and min(t.ready_wait for t in ready) < cfg.confirm_hits * 2:
            ready = []
        if ready:
            in_use = {x.gid for x in self.tracks if x.gid is not None and x.missed == 0}
            for t, (gid, sim, row) in zip(ready, self.ids.assign_many([t.feat for t in ready], self.cam, exclude=in_use)):
                t.gid = gid
                self.ids.update(gid, self.cam, t.feat)
                print(f"Camera {self.cam}: person gets ID {gid} (similarity {sim:.2f}; scores vs known IDs: {row})")
        # explain why someone has no ID yet (every ~2 seconds of frames)
        if self.frame_count % 60 == 0:
            for t in self.tracks:
                if t.gid is None and t.missed == 0:
                    print(f"Camera {self.cam}: a person is still WITHOUT an ID: seen {t.hits} frames, "
                          f"moved={t.moved}, avg confidence={t.conf_sum / max(t.hits, 1):.2f}, "
                          f"has clear view={t.feat is not None}")

        # 7) housekeeping + output
        visible = [self.ids.resolve(t.gid) for t in self.tracks if t.gid is not None and t.missed == 0]
        if len(visible) > 1:
            self.ids.note_together(visible)
        if self.frame_count % 30 == 0:
            self.ids.try_merge()

        out = []
        for t in self.tracks:
            if t.gid is None and t.hits > cfg.confirm_hits * 3:
                continue          # never-moving, unsure object (e.g. clothes on a line): hide it
            if t.missed == 0:
                out.append((tuple(t.bbox), self.ids.resolve(t.gid) if t.gid is not None else None))
        return out