# HR-17: tong hop ket qua evaluate_hr17_full.py -> bang CSV + hinh trong HR17_SIM2SIM/results/
# Chay tu thu muc goc repo: python HR17_SIM2SIM/analyze.py
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = "legged_gym/logs/h2o_evaluation/hr17_full"
OUT = "HR17_SIM2SIM/results"
EARLY = 20  # so mau dau (0,4 s) ma moi dieu kien deu co -> so sanh MPJPE cong bang
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

s = pd.read_csv(f"{SRC}/summary.csv")
s = s.drop_duplicates(subset=["tag", "motion_idx"], keep="last")


def early_mpjpe(tag):
    f = pd.read_csv(f"{SRC}/{tag}_frames.csv")
    g = f[f.frame < EARLY].groupby("motion_idx").motion_mpjpe
    ok = g.count() == EARLY
    return g.mean()[ok].mean()


def agg(df):
    rows = []
    for tag, d in df.groupby("tag", sort=False):
        rows.append(dict(tag=tag, n_motion=len(d), completed=int(d.completed.sum()),
                         completion_rate=d.completed.mean(), survived_s=d.survived_s.mean(),
                         survival_ratio=d.survival_ratio.mean(), mpjpe_mean=d.mpjpe_mean.mean(),
                         mpjpe_first20=early_mpjpe(tag),
                         causes=";".join(f"{k}:{v}" for k, v in d.cause.value_counts().items())))
    return pd.DataFrame(rows)


# ---- (1) Validation theo checkpoint ----
val = agg(s[s.tag.str.startswith("val_ck")])
val["checkpoint"] = val.tag.str.replace("val_ck", "").astype(int)
val = val.sort_values("checkpoint")
val.to_csv(f"{OUT}/validation_by_checkpoint.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(val.checkpoint, val.survived_s, "o-", color="#1f77b4")
ax[0].set(xlabel="Checkpoint (iteration)", ylabel="Thời gian trụ TB (s)", title="(a) Thời gian trụ trên 4 motion Validation")
ax[1].plot(val.checkpoint, val.mpjpe_first20, "o-", color="#d62728")
ax[1].set(xlabel="Checkpoint (iteration)", ylabel="MPJPE 0,4 s đầu (m)", title="(b) MPJPE trên 20 mẫu đầu")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_validation_checkpoints.png", dpi=200); plt.close(fig)

# ---- (2) Test ----
test = s[s.tag.str.startswith("test_ck")]
if len(test):
    test.to_csv(f"{OUT}/test_per_motion.csv", index=False)
    agg(test).to_csv(f"{OUT}/test_summary.csv", index=False)

# ---- (3) Quet tham so vat ly ----
sw = s[s.tag.str.startswith("sweep_")]
if len(sw):
    t = agg(sw)
    t["param"] = t.tag.str.split("_").str[1]
    t["value"] = t.tag.str.split("_").str[2]
    t.to_csv(f"{OUT}/sweep_summary.csv", index=False)
    base = t[t.tag == "sweep_baseline"].iloc[0]
    specs = [("friction", "Hệ số ma sát robot (mặc định 1,0*)", 1.0),
             ("mass", "Hệ số khối lượng link", 1.0),
             ("pd", "Hệ số K_p, K_d", 1.0),
             ("delay", "Trễ điều khiển (bước 0,02 s)", 0)]
    fig, ax = plt.subplots(2, 4, figsize=(13, 5.6))
    for i, (p, lab, b) in enumerate(specs):
        d = t[t.param == p].copy()
        d["x"] = d.value.astype(float)
        d = pd.concat([d, pd.DataFrame([dict(x=b, survived_s=base.survived_s, mpjpe_first20=base.mpjpe_first20)])]).sort_values("x")
        ax[0, i].plot(d.x, d.survived_s, "o-"); ax[0, i].axvline(b, ls="--", c="gray", lw=0.8)
        ax[0, i].set(title=lab, ylabel="Thời gian trụ TB (s)" if i == 0 else None)
        ax[1, i].plot(d.x, d.mpjpe_first20, "o-", c="#d62728"); ax[1, i].axvline(b, ls="--", c="gray", lw=0.8)
        ax[1, i].set(xlabel=lab, ylabel="MPJPE 0,4 s đầu (m)" if i == 0 else None)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_sweep.png", dpi=200); plt.close(fig)

# ---- (4) OOD ----
ood = s[s.tag.str.startswith("ood_ck")]
if len(ood):
    held = s[s.tag == "sweep_baseline"]
    ood = ood.copy()
    ood["group"] = ood.motion_name.str.replace("OOD_", "").str.replace(r"speed2x_.*", "speed2x", regex=True)
    ood.to_csv(f"{OUT}/ood_per_motion.csv", index=False)
    f = pd.read_csv(f"{SRC}/{ood.tag.iloc[0]}_frames.csv")
    e = f[f.frame < EARLY].groupby("motion_idx").motion_mpjpe.mean()
    ood["mpjpe_first20"] = ood.motion_idx.map(e)
    g = ood.groupby("group", sort=False).agg(n=("motion_idx", "size"), completed=("completed", "sum"),
                                             survived_s=("survived_s", "mean"), survival_ratio=("survival_ratio", "mean"),
                                             mpjpe_first20=("mpjpe_first20", "mean")).reset_index()
    fh = pd.read_csv(f"{SRC}/sweep_baseline_frames.csv")
    eh = fh[fh.frame < EARLY].groupby("motion_idx").motion_mpjpe.mean()
    g = pd.concat([pd.DataFrame([dict(group="in-dist (9 held-out)", n=len(held), completed=held.completed.sum(),
                                      survived_s=held.survived_s.mean(), survival_ratio=held.survival_ratio.mean(),
                                      mpjpe_first20=eh.mean())]), g])
    g.to_csv(f"{OUT}/ood_summary.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    c = ["#7f7f7f"] + ["#ff7f0e"] * (len(g) - 1)
    lab = {"in-dist (9 held-out)": "Trong\nphân bố", "stand_still": "Đứng\nyên", "arms_up": "Giơ\ntay",
           "arms_side": "Dang\ntay", "torso_twist": "Xoay\nthân", "wave_right": "Vẫy\ntay", "speed2x": "Đấm\nnhanh ×2"}
    x = [lab.get(k, k) for k in g.group]
    ax[0].bar(x, g.survived_s, color=c); ax[0].set(ylabel="Thời gian trụ TB (s)", title="(a) Thời gian trụ")
    ax[1].bar(x, g.mpjpe_first20, color=c); ax[1].set(ylabel="MPJPE 0,4 s đầu (m)", title="(b) MPJPE 20 mẫu đầu")
    for a in ax:
        a.tick_params(axis="x", labelsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_ood.png", dpi=200); plt.close(fig)

print(val.to_string(index=False))
for n in ["test_summary", "sweep_summary", "ood_summary"]:
    if os.path.exists(f"{OUT}/{n}.csv"):
        print("\n==", n); print(pd.read_csv(f"{OUT}/{n}.csv").to_string(index=False))
