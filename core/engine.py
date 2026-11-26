"""
Inference engine for the DR screening dashboard.

Every step reproduces the research notebooks exactly:
  * preprocessing  : crop retina (gray > 7) -> pad to square -> 384x384 (INTER_AREA) -> ImageNet normalisation
  * model          : timm MaxViT-Tiny backbone + dropout(0.3) + 5-class classifier + severity head (5 fold models)
  * calibration    : one temperature per fold model, softmax(logits / T_k), then averaged
  * uncertainty    : 5 folds x 20 MC-dropout passes on the head (backbone runs once)
  * conformal sets : LAC score, contiguous grade range, q_hat frozen on out-of-fold data
  * explanation    : Grad-CAM (stages.3) / LayerCAM (stages.2) for the ensemble grade, 5-fold consensus
  * ROI boxes      : connected regions holding the top 20% of retinal saliency (max 3)
All thresholds and weights are read from config/decision_config.json (frozen on development data).
"""
from __future__ import annotations
import json, re, time
from pathlib import Path
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
import timm

ROOT = Path(__file__).resolve().parents[1]
CFG = json.load(open(ROOT / "config" / "decision_config.json"))
GRADES = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]
SHORT = ["No DR", "Mild", "Moderate", "Severe", "PDR"]


# ------------------------------------------------------------------ preprocessing
def preprocess(img_rgb: np.ndarray, size: int = 384, tol: int = 7) -> np.ndarray:
    """Identical to the training cache: crop the retina, pad to a square, resize with area interpolation."""
    H, W = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY); m = gray > tol
    r0, r1, c0, c1 = 0, H - 1, 0, W - 1
    if m.any():
        rows = np.where(m.any(1))[0]; cols = np.where(m.any(0))[0]
        if (rows[-1] - rows[0] + 1) >= 0.5 * H and (cols[-1] - cols[0] + 1) >= 0.5 * W:
            r0, r1, c0, c1 = rows[0], rows[-1], cols[0], cols[-1]
    crop = img_rgb[r0:r1 + 1, c0:c1 + 1]; h, w = crop.shape[:2]; side = max(h, w)
    canvas = np.zeros((side, side, 3), np.uint8); canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = crop
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def retina_mask(rgb: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    m = (g > 10).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)


def quality_check(rgb384: np.ndarray) -> dict:
    """Sharpness (Laplacian variance) and contrast inside the retina, as percentiles of the development set."""
    g = cv2.cvtColor(rgb384, cv2.COLOR_RGB2GRAY); m = retina_mask(rgb384)
    if m.sum() < 1000:
        return dict(ok=False, retina_fraction=float(m.mean()), sharpness=0.0, contrast=0.0, sharp_pct=0.0, contrast_pct=0.0,
                    brightness=float(g.mean()), message="No retina detected – please upload a colour fundus photograph.")
    lap = cv2.Laplacian(g, cv2.CV_64F)
    sharp, con, bri = float(lap[m].var()), float(g[m].std()), float(g[m].mean())
    ref = CFG["reference"]
    sp = float(np.searchsorted(ref["sharpness"], sharp) / len(ref["sharpness"]))
    cp = float(np.searchsorted(ref["contrast"], con) / len(ref["contrast"]))
    ok = sp >= 0.05 and cp >= 0.05 and m.mean() > 0.3
    msg = "Image quality is within the range seen during development." if ok else \
          "Image is blurrier or darker than 95% of development images – consider re-capturing."
    return dict(ok=ok, retina_fraction=float(m.mean()), sharpness=sharp, contrast=con, brightness=bri,
                sharp_pct=sp, contrast_pct=cp, message=msg)


def to_tensor(rgb384: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(rgb384.astype(np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(CFG["mean"])[:, None, None]; std = torch.tensor(CFG["std"])[:, None, None]
    return ((x - mean) / std)[None]


# ------------------------------------------------------------------ model
class DRHybridModel(nn.Module):  # identical to the training notebooks
    def __init__(self, backbone_name: str, num_classes: int = 5, dropout_rate: float = 0.30):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=False, num_classes=0, global_pool="avg")
        dim = getattr(self.backbone, "head_hidden_size", None) or self.backbone.num_features
        self.dropout = nn.Dropout(p=dropout_rate)
        self.classifier = nn.Linear(dim, num_classes)
        self.severity_head = nn.Linear(dim, 1)

    def forward(self, x):
        f = self.dropout(self.backbone(x))
        return self.classifier(f), self.severity_head(f).squeeze(1)


def find_weights(folder: Path) -> dict:
    files = [p for p in Path(folder).glob("*.pth")]
    bad = ("latest", "classifier", "controlled", "idrid", "adapted", "fovea")
    out = {}
    for k in range(CFG["num_folds"]):
        c = [p for p in files if re.search(rf"fold_?{k}(?!\d)", p.name.lower()) and not any(b in p.name.lower() for b in bad)]
        c = sorted(c, key=lambda p: ("final_best" not in p.name, "best" not in p.name, len(p.name)))
        if c: out[k] = c[0]
    return out


def load_models(folder: Path, device: torch.device):
    paths = find_weights(folder)
    if len(paths) < CFG["num_folds"]:
        raise FileNotFoundError(f"Found {len(paths)} of {CFG['num_folds']} fold weight files in {folder}")
    models = []
    for k in range(CFG["num_folds"]):
        ck = torch.load(paths[k], map_location="cpu", weights_only=False); st = ck
        if isinstance(ck, dict):
            for key in ("model_state_dict", "state_dict", "model"):
                if key in ck and isinstance(ck[key], dict): st = ck[key]; break
        st = {kk[7:] if kk.startswith("module.") else kk: v for kk, v in st.items()}
        m = DRHybridModel(CFG["model_name"], 5, CFG["dropout"]); m.load_state_dict(st, strict=True)
        models.append(m.to(device).eval())
    return models, paths


# ------------------------------------------------------------------ grading + uncertainty
def softmax_np(z, T=1.0):
    z = np.asarray(z, np.float64) / T; z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)


def entropy(p): return float(-(p * np.log(np.clip(p, 1e-12, 1))).sum())


@torch.no_grad()
def grade(models, rgb384: np.ndarray, device, progress=None) -> dict:
    x = to_tensor(rgb384).to(device); T = CFG["temperatures"]; R = CFG["mc_passes"]; p_drop = CFG["dropout"]
    fold_p, mc_p, sev = [], [], []
    for k, m in enumerate(models):
        feats = m.backbone(x).float()
        det = m.classifier(feats).cpu().numpy()[0]
        sev.append(float(m.severity_head(feats).cpu()[0, 0]))
        g = torch.Generator(device=feats.device); g.manual_seed(CFG["seed"] + 1000 * k)
        for _ in range(R):
            keep = (torch.rand(feats.shape, generator=g, device=feats.device) >= p_drop).float()
            mc_p.append(softmax_np(m.classifier(feats * keep / (1 - p_drop)).cpu().numpy()[0], T[k]))
        fold_p.append(softmax_np(det, T[k]))
        if progress: progress(k + 1)
    fold_p, mc_p = np.array(fold_p), np.array(mc_p)
    P = fold_p.mean(0); pbar = mc_p.mean(0); pred = int(P.argmax())
    tot = entropy(pbar); alea = float(np.mean([entropy(p) for p in mc_p]))
    U = float(1 - pbar.max())
    fold_votes = fold_p.argmax(1).tolist()
    return dict(probs=P.tolist(), pred=pred, confidence=float(P.max()), p_referable=float(P[2:].sum()),
                fold_probs=fold_p.tolist(), fold_votes=fold_votes, fold_agreement=float(np.mean(np.array(fold_votes) == pred)),
                uncertainty=U, total_entropy=tot, mutual_information=max(tot - alea, 0.0),
                expected_urgency=float(P @ np.array(CFG["urgency"])), severity_score=float(np.mean(sev)))


def conformal_set(probs, level="90"):
    q = CFG["conformal_qhat"][level]; p = np.asarray(probs)
    keep = np.where(p >= 1 - q)[0]
    if len(keep) == 0: keep = [int(p.argmax())]
    return list(range(int(min(keep)), int(max(keep)) + 1))


def pct(value, ref): return float(np.searchsorted(ref, value) / len(ref))


def decide(g: dict) -> dict:
    """All rules frozen on out-of-fold data (see paper, Section III)."""
    tau = CFG["referral_thresholds"][CFG["primary_referral"]]
    refer = g["p_referable"] >= tau
    second_look = (not refer) and g["uncertainty"] >= CFG["second_look_uncertainty"]
    auto_ok = g["uncertainty"] <= CFG["auto_report_uncertainty"]
    ref = CFG["reference"]; w = CFG["priority_weights"]
    s_pct, u_pct = pct(g["expected_urgency"], ref["expected_urgency"]), pct(g["uncertainty"], ref["uncertainty"])
    priority = 100 * (w[0] * s_pct + w[1] * u_pct)
    urgent = g["pred"] >= 3 or (sum(g["probs"][3:]) >= 0.5)
    if refer and urgent: action, level = "URGENT referral to ophthalmologist", "urgent"
    elif refer: action, level = "Refer to ophthalmologist (non-urgent)", "refer"
    elif second_look: action, level = "Second look by a grader before discharge", "review"
    else: action, level = "Routine re-screening", "routine"
    follow = {0: "Re-screen in 12 months; continue diabetes care.",
              1: "Re-screen in 6–12 months; reinforce glycaemic and blood-pressure control.",
              2: "Ophthalmology review within about 3 months.",
              3: "Ophthalmology review within weeks (urgent).",
              4: "Same-week ophthalmology review (urgent)."}[g["pred"]]
    return dict(tau=tau, refer=bool(refer), second_look=bool(second_look), auto_ok=bool(auto_ok), urgent=bool(refer and urgent),
                priority=float(priority), severity_pct=s_pct, uncertainty_pct=u_pct, action=action, level=level, follow_up=follow,
                set90=conformal_set(g["probs"], "90"), set95=conformal_set(g["probs"], "95"))


# ------------------------------------------------------------------ explanation
def _module(m, name):
    for part in name.split("."): m = getattr(m, part)
    return m


def explain(models, rgb384: np.ndarray, target: int, device, n_models=None, progress=None) -> dict:
    """Grad-CAM and LayerCAM of the ensemble grade, averaged over fold models (consensus)."""
    x = to_tensor(rgb384).to(device); res = CFG["cam_res"]; mask = retina_mask(rgb384)
    small = cv2.resize(mask.astype(np.uint8), (res, res), interpolation=cv2.INTER_NEAREST).astype(bool)
    use = models if n_models is None else models[:n_models]
    gcs, lcs = [], []
    for k, m in enumerate(use):
        acts, grads, hs = {}, {}, []
        for key, name in [("gc", CFG["gradcam_layer"]), ("lc", CFG["layercam_layer"])]:
            def fwd(mod, inp, out, key=key):
                acts[key] = out; out.register_hook(lambda gr, key=key: grads.__setitem__(key, gr))
            hs.append(_module(m, name).register_forward_hook(fwd))
        m.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits, _ = m(x); logits[0, target].backward()
        for h in hs: h.remove()
        gc = F.relu((grads["gc"].mean((2, 3), keepdim=True) * acts["gc"]).sum(1))
        lc = F.relu((F.relu(grads["lc"]) * acts["lc"]).sum(1))
        for cam, store in [(gc, gcs), (lc, lcs)]:
            c = F.interpolate(cam[:, None].float(), size=(res, res), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy() * small
            store.append(c / c.max() if c.max() > 0 else c)
        if progress: progress(k + 1)
    out = {}
    for key, maps in [("gradcam", gcs), ("layercam", lcs)]:
        c = np.mean(maps, 0) * small; out[key] = (c / c.max() if c.max() > 0 else c).astype(np.float32)
    return out


def roi_boxes(cam96: np.ndarray, rgb384: np.ndarray, frac=None, min_area=0.005, max_boxes=None):
    frac = frac or CFG["roi_top_fraction"]; max_boxes = max_boxes or CFG["roi_max_boxes"]
    mask = retina_mask(rgb384); cam = cv2.resize(cam96.astype(np.float32), (384, 384), interpolation=cv2.INTER_LINEAR) * mask
    if mask.sum() == 0 or cam.max() <= 0: return []
    thr = np.quantile(cam[mask], 1 - frac); binary = ((cam >= thr) & mask).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, 8); boxes = []
    for c in range(1, n):
        area = stats[c, cv2.CC_STAT_AREA]
        if area < min_area * mask.sum(): continue
        reg = lab == c
        boxes.append(dict(x=int(stats[c, 0]), y=int(stats[c, 1]), w=int(stats[c, 2]), h=int(stats[c, 3]),
                          area=float(area / mask.sum()), saliency=float(cam[reg].mean())))
    return sorted(boxes, key=lambda b: -b["saliency"] * b["area"])[:max_boxes]


def overlay(rgb384: np.ndarray, cam96: np.ndarray, alpha=0.45, boxes=None) -> np.ndarray:
    cam = cv2.resize(cam96.astype(np.float32), (384, 384), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0, 1)), cv2.COLORMAP_JET)[:, :, ::-1]
    out = (rgb384 * (1 - alpha) + heat * alpha).astype(np.uint8)
    out[~retina_mask(rgb384)] = rgb384[~retina_mask(rgb384)]
    if boxes:
        for i, b in enumerate(boxes):
            cv2.rectangle(out, (b["x"], b["y"]), (b["x"] + b["w"], b["y"] + b["h"]), (255, 235, 0), 2)
            cv2.putText(out, str(i + 1), (b["x"] + 3, b["y"] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 235, 0), 2)
    return out


def draw_boxes(rgb384: np.ndarray, boxes) -> np.ndarray:
    out = rgb384.copy()
    for i, b in enumerate(boxes):
        cv2.rectangle(out, (b["x"], b["y"]), (b["x"] + b["w"], b["y"] + b["h"]), (255, 235, 0), 2)
        cv2.putText(out, str(i + 1), (b["x"] + 3, b["y"] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 235, 0), 2)
    return out
