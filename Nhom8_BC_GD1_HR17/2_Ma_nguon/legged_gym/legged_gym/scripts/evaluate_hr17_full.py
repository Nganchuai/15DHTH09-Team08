# HR-17: danh gia day du (khong dung khi ket thuc som) + quet tham so vat ly.
# Phat trien tu evaluate_hr17.py. Moi motion trong motion_file duoc chay 1 lan;
# ket thuc som duoc GHI LAI (so buoc tru duoc, nguyen nhan) thay vi raise.
#
# Vi du:
#   python legged_gym/legged_gym/scripts/evaluate_hr17_full.py \
#       motion.motion_file=$PWD/HR17_DATA_SPLIT/validation.pkl \
#       load_run=26_11_16_17-27-39_ checkpoint=100 \
#       +hr17.tag=val_ck100 +hr17.friction=0.5 +hr17.mass_scale=1.2 \
#       +hr17.pd_scale=0.8 +hr17.delay=2
import os
import csv

import isaacgym
from isaacgym import gymapi
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *
from legged_gym.utils import task_registry

import numpy as np
import joblib
import torch
import hydra
from omegaconf import DictConfig, OmegaConf
from easydict import EasyDict

FIRST_N = 46  # so mau dau dung de so sanh cong bang (bang 4.3 cua bao cao)


@hydra.main(version_base=None, config_path="../cfg", config_name="config_teleop")
def evaluate(cfg_hydra: DictConfig) -> None:
    cfg_hydra = EasyDict(OmegaConf.to_container(cfg_hydra, resolve=True))
    cfg_hydra.physics_engine = gymapi.SIM_PHYSX
    hr = EasyDict(cfg_hydra.get("hr17", {}) or {})
    tag = str(hr.get("tag", "default"))

    env_cfg, train_cfg = cfg_hydra, cfg_hydra.train
    env_cfg.env.num_envs = 1
    env_cfg.viewer.debug_viz = False
    env_cfg.motion.visualize = False
    env_cfg.terrain.curriculum = False
    env_cfg.terrain.mesh_type = 'trimesh'
    env_cfg.noise.add_noise = False
    env_cfg.env.episode_length_s = 20
    env_cfg.env.test = True
    env_cfg.env.im_eval = True

    dr = env_cfg.domain_rand
    # Tat TOAN BO ngau nhien hoa (evaluate_hr17.py cu quen tat torque RFI va motion_ref_xyz)
    for k in ["randomize_friction", "push_robots", "randomize_base_mass", "randomize_rfi_lim",
              "randomize_pd_gain", "randomize_link_mass", "randomize_base_com", "randomize_ctrl_delay",
              "randomize_torque_rfi", "randomize_motion_ref_xyz", "motion_package_loss"]:
        if k in dr:
            dr[k] = False
    if hr.get("keep_rfi", False):  # tai lap dieu kien cua evaluate_hr17.py cu
        dr.randomize_torque_rfi = True
        dr.randomize_motion_ref_xyz = True

    # ----- Quet tham so vat ly: dat khoang ngau nhien [v, v] => gia tri co dinh -----
    if "friction" in hr:
        dr.randomize_friction = True
        dr.friction_range = [float(hr.friction), float(hr.friction)]
    if "mass_scale" in hr:
        dr.randomize_link_mass = True
        dr.link_mass_range = [float(hr.mass_scale), float(hr.mass_scale)]
    if "pd_scale" in hr:
        dr.randomize_pd_gain = True
        dr.kp_range = [float(hr.pd_scale), float(hr.pd_scale)]
        dr.kd_range = [float(hr.pd_scale), float(hr.pd_scale)]
    if "delay" in hr:
        dr.randomize_ctrl_delay = True
        dr.ctrl_delay_step_range = [int(hr.delay), int(hr.delay)]

    env, _ = task_registry.make_env_hydra(name=cfg_hydra.task, hydra_cfg=cfg_hydra, env_cfg=env_cfg)
    env.begin_seq_motion_samples()
    obs = env.get_observations()

    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=cfg_hydra.task, args=cfg_hydra, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device)
    print('Loaded policy from: ', task_registry.loaded_policy_path, flush=True)

    out_dir = os.path.join(LEGGED_GYM_ROOT_DIR, "logs", "h2o_evaluation", "hr17_full")
    os.makedirs(out_dir, exist_ok=True)
    frame_csv = os.path.join(out_dir, f"{tag}_frames.csv")
    summary_csv = os.path.join(out_dir, "summary.csv")

    num_motions = int(env._motion_lib._num_unique_motions)
    motion_names = list(joblib.load(env_cfg.motion.motion_file).keys())  # cung thu tu voi motion lib
    params = dict(friction=hr.get("friction", ""), mass_scale=hr.get("mass_scale", ""),
                  pd_scale=hr.get("pd_scale", ""), delay=hr.get("delay", ""), keep_rfi=bool(hr.get("keep_rfi", False)))
    rows = []
    with open(frame_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["motion_idx", "frame", "motion_mpjpe"])
        for m in range(num_motions):
            name = motion_names[m]
            motion_len = float(env.motion_len[0].item())
            vals = []
            for _ in range(int(env.max_episode_length) + 10):
                with torch.no_grad():
                    actions = policy(obs.detach())
                obs, _, _, dones, infos = env.step(actions.detach())
                if "mpjpe" in infos:
                    v = float(torch.as_tensor(infos["mpjpe"]).reshape(-1)[0].item())
                    w.writerow([m, len(vals), v])
                    vals.append(v)
                if bool(torch.as_tensor(dones).any().item()):
                    break
            completed = bool(torch.as_tensor(getattr(env, "time_out_by_1time_motion", False)).any().item())
            grav = bool(torch.as_tensor(getattr(env, "hr17_gravity_termination", False)).any().item())
            cont = bool(torch.as_tensor(getattr(env, "hr17_contact_termination", False)).any().item())
            refd = bool(torch.as_tensor(getattr(env, "hr17_ref_distance_termination", False)).any().item())
            cause = "completed" if completed else ("gravity" if grav else "contact" if cont else "ref_distance" if refd else "other")
            gx = float(torch.as_tensor(getattr(env, "hr17_gravity_x", torch.zeros(1)))[0].item())
            gy = float(torch.as_tensor(getattr(env, "hr17_gravity_y", torch.zeros(1)))[0].item())
            survived = len(vals) * env.dt
            rows.append(dict(tag=tag, checkpoint=cfg_hydra.checkpoint, motion_file=os.path.basename(env_cfg.motion.motion_file),
                             **params, motion_idx=m, motion_name=name, motion_len_s=round(motion_len, 3),
                             n_samples=len(vals), survived_s=round(survived, 3),
                             survival_ratio=round(min(survived / motion_len, 1.0), 4) if motion_len > 0 else "",
                             completed=completed, cause=cause, gx=round(gx, 4), gy=round(gy, 4),
                             mpjpe_mean=round(float(np.mean(vals)), 5) if vals else "",
                             mpjpe_first46=round(float(np.mean(vals[:FIRST_N])), 5) if len(vals) >= FIRST_N else "",
                             mpjpe_final=round(vals[-1], 5) if vals else ""))
            print(f"[HR17] {tag} motion {m+1}/{num_motions} {name}: {cause}, "
                  f"{survived:.2f}/{motion_len:.2f}s, MPJPE mean {rows[-1]['mpjpe_mean']}", flush=True)
            if m + 1 < num_motions:
                env.forward_motion_samples()
                obs = env.get_observations()

    new_file = not os.path.exists(summary_csv)
    with open(summary_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new_file:
            w.writeheader()
        w.writerows(rows)
    print("[HR17] DONE", tag, "->", summary_csv, flush=True)


if __name__ == '__main__':
    evaluate()
