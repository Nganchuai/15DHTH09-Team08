import sys
from legged_gym import LEGGED_GYM_ROOT_DIR
import os

import isaacgym
from isaacgym import gymapi
from legged_gym.envs import *
from legged_gym.utils import  get_args, export_policy_as_jit, export_policy_as_onnx, task_registry, Logger

import numpy as np
import torch
from termcolor import colored
import hydra
from omegaconf import DictConfig, OmegaConf
from easydict import EasyDict
from legged_gym.utils.helpers import class_to_dict

NOROSPY = False
try:
    import rospy
except:
    NOROSPY = True
# from std_msgs.msg import String, Header, Float64MultiArray

command_state = {
    'vel_forward': 0.0,
    'vel_side': 0.0,
    'orientation': 0.0,
}

override = False

EXPORT_ONNX = False


def dict_compare(d1, d2):
    d1_keys = set(d1.keys())
    d2_keys = set(d2.keys())
    shared_keys = d1_keys.intersection(d2_keys)
    added = d1_keys - d2_keys
    removed = d2_keys - d1_keys
    modified = {o : (d1[o], d2[o]) for o in shared_keys if d1[o] != d2[o]}
    same = set(o for o in shared_keys if d1[o] == d2[o])
    return added, removed, modified, same

@hydra.main(
    version_base=None,
    config_path="../cfg",
    config_name="config_teleop",
)
def play(cfg_hydra: DictConfig) -> None:
    cfg_hydra = EasyDict(OmegaConf.to_container(cfg_hydra, resolve=True))
    cfg_hydra.physics_engine = gymapi.SIM_PHYSX
    
    # env_cfg, train_cfg = task_registry.get_cfgs(name=cfg_hydra.task)
    # import ipdb; ipdb.set_trace()
    
    env_cfg, train_cfg = cfg_hydra, cfg_hydra.train
    

    ##### Compare two configs. 
    # env_cfg_, train_cfg_prev = task_registry.get_cfgs(name=cfg_hydra.task)
    # env_cfg_, train_cfg_prev = class_to_dict(env_cfg_), class_to_dict(train_cfg_prev)
    # for k, v in env_cfg_.items():
    #     if isinstance(v, dict):
    #         for kk, vv in v.items():
    #             if not vv == env_cfg[k][kk]:
    #                 print(k, kk)
    #                 import ipdb; ipdb.set_trace()
    #                 print('...')
        
    #     elif not v == env_cfg[k]:
    #         import ipdb; ipdb.set_trace()
    #         print('...')

    # override some parameters for testing
    # env_cfg.env.num_envs = min(env_cfg.env.num_envs, 100)

    # if not env_cfg.train_velocity_estimation:
    env_cfg.env.num_envs = 1
    env_cfg.viewer.debug_viz = True
    env_cfg.motion.visualize = False
    # env_cfg.terrain.num_rows = 5
    # env_cfg.terrain.num_cols = 5
    env_cfg.terrain.curriculum = False
    env_cfg.terrain.mesh_type = 'trimesh'
    # env_cfg.terrain.mesh_type = 'plane'
    # if env_cfg.terrain.mesh_type == 'trimesh':
    #     env_cfg.terrain.terrain_types = ['flat', 'rough', 'low_obst']  # do not duplicate!
    #     env_cfg.terrain.terrain_proportions = [1.0, 0.0, 0.0]
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.randomize_base_mass = False
    env_cfg.env.episode_length_s = 20
    env_cfg.domain_rand.randomize_rfi_lim = False
    env_cfg.domain_rand.randomize_pd_gain = False
    env_cfg.domain_rand.randomize_link_mass = False
    env_cfg.domain_rand.randomize_base_com = False
    env_cfg.domain_rand.randomize_ctrl_delay = False
    env_cfg.domain_rand.ctrl_delay_step_range = [1, 3]



    # env_cfg.asset.termination_scales.max_ref_motion_distance = 1



    env_cfg.env.test = True
    env_cfg.env.im_eval = True

    if env_cfg.motion.realtime_vr_keypoints:
        env_cfg.asset.terminate_by_1time_motion = False
        env_cfg.asset.terminate_by_ref_motion_distance = False
        rospy.init_node("avppose_subscriber")
        from avp_pose_subscriber import AVPPoseInfo
        avpposeinfo = AVPPoseInfo()
        rospy.Subscriber("avp_pose", Float64MultiArray, avpposeinfo.avp_callback, queue_size=1)
    if cfg_hydra.joystick:
        env_cfg.commands.ranges.lin_vel_x = [0.0, 0.0]
        env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
        env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]
        from pynput import keyboard
        from legged_gym.utils import key_response_fn

    # prepare environment
    
    env, _ = task_registry.make_env_hydra(name=cfg_hydra.task, hydra_cfg=cfg_hydra, env_cfg=env_cfg)

    logger = Logger(env.dt)
    robot_index = 0 # which robot is used for logging
    joint_index = 4 # which joint is used for logging
    stop_state_log = 200 # number of steps before plotting states
    stop_rew_log = env.max_episode_length + 1 # number of steps before print average episode rewards


    env.begin_seq_motion_samples()
    obs = env.get_observations()
    
    if env_cfg.motion.realtime_vr_keypoints:
        init_root_pos = env._rigid_body_pos[..., 0, :].clone()
        init_avp_pos = avpposeinfo.avp_pose.copy()
        init_root_offset = init_root_pos[0, :2] - init_avp_pos[2, :2]
    # import ipdb; ipdb.set_trace()
    # obs[:, 9:12] = torch.Tensor([0.5, 0, 0])
    # load policy
    train_cfg.runner.resume = True
    
    
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=cfg_hydra.task, args=cfg_hydra, train_cfg=train_cfg)
    
    policy = ppo_runner.get_inference_policy(device=env.device)
    exported_policy_name = str(task_registry.loaded_policy_path.split('/')[-2]) + str(task_registry.loaded_policy_path.split('/')[-1])
    print('Loaded policy from: ', task_registry.loaded_policy_path)

    # export policy as a jit module (used to run it from C++)
    if EXPORT_POLICY:
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'policies')
        export_policy_as_jit(ppo_runner.alg.actor_critic, path, exported_policy_name)
        print('Exported policy as jit script to: ', os.path.join(path, exported_policy_name))
    if EXPORT_ONNX:
        exported_onnx_name = exported_policy_name.replace('.pt', '.onnx')
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'policies')
        export_policy_as_onnx(ppo_runner.alg.actor_critic, path, exported_onnx_name, onnx_num_observations=env_cfg.env.num_observations)
        print('Exported policy as onnx to: ', os.path.join(path, exported_onnx_name))
        
    
    if cfg_hydra.joystick:
        print(colored("joystick on", "green"))
        key_response = key_response_fn(mode='vel')
        def on_press(key):
            global command_state
            try:
                # print(key.char)
                key_response(key, command_state, env)
            except AttributeError:
                pass

        listener = keyboard.Listener(on_press=on_press)
        listener.start()


    # ===== HR17 VALIDATION EVALUATION =====
    import csv

    eval_dir = os.path.join(
        LEGGED_GYM_ROOT_DIR, "logs", "h2o_evaluation"
    )
    os.makedirs(eval_dir, exist_ok=True)

    eval_csv = os.path.join(eval_dir, f"validation_mpjpe_model{cfg_hydra.checkpoint}.csv")

    target_motions = 4
    completed_motions = 0
    eval_frame = 0
    eval_episode = 0

    max_total_steps = target_motions * (
        int(env.max_episode_length) + 10
    )

    print("Validation CSV:", eval_csv, flush=True)
    print("Bat dau danh gia 4 motion...", flush=True)

    with open(eval_csv, "w", newline="") as eval_file:
        writer = csv.writer(eval_file)
        writer.writerow(["frame", "episode", "motion_mpjpe"])

        for step in range(max_total_steps):
            with torch.no_grad():
                actions = policy(obs.detach())

            obs, _, rews, dones, infos = env.step(actions.detach())

            if "mpjpe" in infos:
                values = infos["mpjpe"]

                if torch.is_tensor(values):
                    values = values.detach().cpu().reshape(-1).tolist()
                elif not isinstance(values, (list, tuple)):
                    values = [values]

                for value in values:
                    writer.writerow([
                        eval_frame,
                        eval_episode,
                        float(value)
                    ])
                    eval_frame += 1

                eval_file.flush()

            done = bool(torch.as_tensor(dones).any().item())

            if done:
                timeout_flag = getattr(
                    env, "time_out_by_1time_motion", False
                )
                motion_finished = bool(
                    torch.as_tensor(timeout_flag).any().item()
                )

                if not motion_finished:
                    early = getattr(env, "hr17_early_termination", None)
                    timeout = getattr(env, "hr17_motion_timeout", None)
                    term_step = getattr(env, "hr17_termination_step", None)

                    print("===== HR17 TERMINATION DEBUG =====", flush=True)
                    print("Motion:", completed_motions + 1, flush=True)
                    print("Early termination:", early, flush=True)
                    print("Contact termination:", getattr(env, "hr17_contact_termination", None), flush=True)
                    print("Gravity termination:", getattr(env, "hr17_gravity_termination", None), flush=True)
                    print("Gravity X:", getattr(env, "hr17_gravity_x", None), flush=True)
                    print("Gravity Y:", getattr(env, "hr17_gravity_y", None), flush=True)
                    print("Gravity X limit:", getattr(env, "hr17_gravity_x_limit", None), flush=True)
                    print("Gravity Y limit:", getattr(env, "hr17_gravity_y_limit", None), flush=True)
                    print("Reference-distance termination:", getattr(env, "hr17_ref_distance_termination", None), flush=True)
                    print("Motion timeout:", timeout, flush=True)
                    print("Termination step:", term_step, flush=True)
                    print("Dones:", dones, flush=True)
                    print("MPJPE:", infos.get("mpjpe"), flush=True)

                    raise RuntimeError(
                        f"Motion {completed_motions + 1} ket thuc som. "
                        "Da in thong tin termination de chan doan."
                    )

                completed_motions += 1

                print(
                    f"Hoan thanh motion {completed_motions}/{target_motions}; "
                    f"MPJPE frames: {eval_frame}",
                    flush=True
                )

                if completed_motions == target_motions:
                    break

                eval_episode = completed_motions
                env.forward_motion_samples()
                obs = env.get_observations()

        if completed_motions != target_motions:
            raise RuntimeError(
                f"Chi hoan thanh {completed_motions}/{target_motions} motion."
            )

    print("HOAN THANH VALIDATION!", flush=True)
    print("Tong so motion:", completed_motions, flush=True)
    print("Tong so frame:", eval_frame, flush=True)
    print("CSV:", eval_csv, flush=True)


if __name__ == '__main__':
    EXPORT_POLICY = False
    RECORD_FRAMES = False
    MOVE_CAMERA = False
    # args = get_args()
    play()