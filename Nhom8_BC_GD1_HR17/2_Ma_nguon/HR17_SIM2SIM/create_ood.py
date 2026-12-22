# HR-17: tao tap chuyen dong ngoai phan bo (OOD) va tap held-out (Validation + Test).
# Du lieu goc stable_punch.pkl: chan va goc (root) co dinh, chi than tren chuyen dong (dam).
# Cac motion OOD duoc tong hop bang cach thay quy dao 19 khop than tren theo cac dong tac
# KHONG co trong tap Train (gio tay, dang tay, xoay than, vay tay) + phat lai dam nhanh gap 2.
# Chay tu thu muc goc repo:  python HR17_SIM2SIM/create_ood.py
import joblib
import numpy as np

FPS = 30
# Truc quay cua 19 khop H1 (theo phc/utils/torch_h1_humanoid_batch.py)
AXIS = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0],
                 [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0],
                 [0, 0, 1],
                 [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0],
                 [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float64)
TORSO, L_SP, L_SR, L_SY, L_EL, R_SP, R_SR, R_SY, R_EL = 10, 11, 12, 13, 14, 15, 16, 17, 18

val = joblib.load("HR17_DATA_SPLIT/validation.pkl")
test = joblib.load("HR17_DATA_SPLIT/test.pkl")
ref = next(iter(val.values()))
q0 = ref["pose_aa"][0, 1:20].sum(-1)  # tu the dau cua motion Validation dau tien


def ease(t):  # 0 -> 1 muot (cosine)
    t = np.clip(t, 0, 1)
    return 0.5 - 0.5 * np.cos(np.pi * t)


def make(q):  # q: (N, 19) -> dict cung dinh dang stable_punch.pkl
    n = len(q)
    pose = np.zeros((n, 22, 3), dtype=np.float32)
    pose[:, 0] = ref["pose_aa"][0, 0]
    pose[:, 1:20] = (AXIS[None] * q[:, :, None]).astype(np.float32)
    return {"root_trans_offset": np.repeat(ref["root_trans_offset"][:1], n, 0).astype(np.float32),
            "pose_aa": pose, "dof": q.astype(np.float32),
            "root_rot": np.repeat(ref["root_rot"][:1], n, 0).astype(np.float32),
            "smpl_joints": np.repeat(ref["smpl_joints"][:1], n, 0).astype(np.float32), "fps": FPS}


def raise_hold_lower(targets, total=5.0):
    """0-0.5s giu, 0.5-2s di toi muc tieu, giu toi 3s, 3-4.5s ve lai, giu toi het."""
    t = np.arange(int(total * FPS)) / FPS
    a = ease((t - 0.5) / 1.5) - ease((t - 3.0) / 1.5)
    q = np.repeat(q0[None], len(t), 0)
    for j, v in targets.items():
        q[:, j] = q0[j] + a * (v - q0[j])
    return q


ood = {}
ood["OOD_stand_still"] = make(np.repeat(q0[None], 4 * FPS, 0))
ood["OOD_arms_up"] = make(raise_hold_lower({L_SP: -2.5, R_SP: -2.5, L_EL: 0.0, R_EL: 0.0, L_SR: 0.2, R_SR: -0.2}))
ood["OOD_arms_side"] = make(raise_hold_lower({L_SR: 1.4, R_SR: -1.4, L_SP: 0.0, R_SP: 0.0, L_EL: 0.0, R_EL: 0.0}))

t = np.arange(5 * FPS) / FPS
q = np.repeat(q0[None], len(t), 0)
q[:, TORSO] = q0[TORSO] + 0.7 * np.sin(2 * np.pi * 0.5 * (t - 0.5)) * (ease((t - 0.5) / 0.5) - ease((t - 4.0) / 0.5))
ood["OOD_torso_twist"] = make(q)

q = raise_hold_lower({R_SP: -2.0, R_SR: -0.4, R_EL: 0.8}, total=5.0)
wave = 0.5 * np.sin(2 * np.pi * 1.5 * t) * (ease((t - 1.5) / 0.3) - ease((t - 3.0) / 0.3))
q[:, R_EL] += wave
ood["OOD_wave_right"] = make(q)

# Dam nhanh gap 2: cung du lieu Validation, phat o 60 FPS (van toc gap doi so voi Train)
for k, v in val.items():
    v2 = dict(v)
    v2["fps"] = 60
    ood["OOD_speed2x_" + k] = v2

joblib.dump(ood, "HR17_SIM2SIM/ood.pkl")
joblib.dump({**val, **test}, "HR17_SIM2SIM/heldout.pkl")

train = joblib.load("HR17_DATA_SPLIT/train.pkl")
tr = np.concatenate([m["pose_aa"][:, 1:20].sum(-1) for m in train.values()])
lo, hi = tr.min(0), tr.max(0)
print("Khop than tren | Train min..max | OOD min..max")
names = ["torso", "L_sh_pitch", "L_sh_roll", "L_sh_yaw", "L_elbow", "R_sh_pitch", "R_sh_roll", "R_sh_yaw", "R_elbow"]
oq = np.concatenate([m["pose_aa"][:, 1:20].sum(-1) for k, m in ood.items() if not k.startswith("OOD_speed")])
for i, n in zip(range(10, 19), names):
    print(f"{n:11s} | {lo[i]:+.2f}..{hi[i]:+.2f} | {oq[:, i].min():+.2f}..{oq[:, i].max():+.2f}")
for k, m in ood.items():
    print(k, len(m["pose_aa"]), "frames @", m["fps"], "fps")
assert len(ood) == 9 and len({**val, **test}) == 9
