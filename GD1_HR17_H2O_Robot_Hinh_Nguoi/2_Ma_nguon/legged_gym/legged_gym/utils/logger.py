# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
from multiprocessing import Process, Value

class Logger:
    def __init__(self, dt):
        self.state_log = defaultdict(list)
        self.rew_log = defaultdict(list)
        self.dt = dt
        self.num_episodes = 0
        self.plot_process = None

    def log_state(self, key, value):
        self.state_log[key].append(value)

    def log_states(self, dict):
        for key, value in dict.items():
            self.log_state(key, value)

    def log_rewards(self, dict, num_episodes):
        for key, value in dict.items():
            if 'rew' in key:
                try:
                    self.rew_log[key].append(value.item() * num_episodes)
                except:
                    ...
                    # self.rew_log[key].append(value * num_episodes)
        self.num_episodes += num_episodes

    def reset(self):
        self.state_log.clear()
        self.rew_log.clear()

    def plot_states(self):
        self.plot_process = Process(target=self._plot)
        self.plot_process.start()


    def _plot(self):
        nb_rows = 3
        nb_cols = 3

        # Tang kich thuoc va do phan giai anh
        fig, axs = plt.subplots(
            nb_rows,
            nb_cols,
            figsize=(22, 16),
            dpi=150
        )

        for key, value in self.state_log.items():
            time = np.linspace(0, len(value) * self.dt, len(value))
            break

        log = self.state_log

        # 1. Joint targets and measured positions
        a = axs[1, 0]
        if log["dof_pos"]:
            a.plot(time, log["dof_pos"], label='Measured')
        if log["dof_pos_target"]:
            a.plot(time, log["dof_pos_target"], label='Target')
        a.set(xlabel='Time [s]', ylabel='Position [rad]', title='DOF Position')
        a.legend(fontsize=8)

        # 2. Joint velocity
        a = axs[1, 1]
        if log["dof_vel"]:
            a.plot(time, log["dof_vel"], label='Measured')
        if log["dof_vel_target"]:
            a.plot(time, log["dof_vel_target"], label='Target')
        a.set(xlabel='Time [s]', ylabel='Velocity [rad/s]', title='Joint Velocity')
        a.legend(fontsize=8)

        # 3. Base velocity x
        a = axs[0, 0]
        if log["base_vel_x"]:
            a.plot(time, log["base_vel_x"], label='Measured')
        if log["command_x"]:
            a.plot(time, log["command_x"], label='Commanded')
        a.set(xlabel='Time [s]', ylabel='Base lin vel [m/s]', title='Base Velocity X')
        a.legend(fontsize=8)

        # 4. Base velocity y
        a = axs[0, 1]
        if log["base_vel_y"]:
            a.plot(time, log["base_vel_y"], label='Measured')
        if log["command_y"]:
            a.plot(time, log["command_y"], label='Commanded')
        a.set(xlabel='Time [s]', ylabel='Base lin vel [m/s]', title='Base Velocity Y')
        a.legend(fontsize=8)

        # 5. Base velocity yaw
        a = axs[0, 2]
        if log["base_vel_yaw"]:
            a.plot(time, log["base_vel_yaw"], label='Measured')
        if log["command_yaw"]:
            a.plot(time, log["command_yaw"], label='Commanded')
        a.set(xlabel='Time [s]', ylabel='Base ang vel [rad/s]', title='Base Velocity Yaw')
        a.legend(fontsize=8)

        # 6. Base velocity z
        a = axs[1, 2]
        if log["base_vel_z"]:
            a.plot(time, log["base_vel_z"], label='Measured')
        a.set(xlabel='Time [s]', ylabel='Base lin vel [m/s]', title='Base Velocity Z')
        a.legend(fontsize=8)

        # 7. Contact forces
        a = axs[2, 0]
        if log["contact_forces_z"]:
            forces = np.array(log["contact_forces_z"])
            for i in range(forces.shape[1]):
                a.plot(time, forces[:, i], label=f'Force {i}')
        a.set(xlabel='Time [s]', ylabel='Force Z [N]', title='Vertical Contact Forces')
        a.legend(fontsize=8)

        # 8. Torque/velocity curves
        a = axs[2, 1]
        if log["dof_vel"] != [] and log["dof_torque"] != []:
            a.plot(log["dof_vel"], log["dof_torque"], 'x', label='Measured')
        a.set(xlabel='Joint vel [rad/s]', ylabel='Joint torque [Nm]',
              title='Torque / Velocity Curves')
        a.legend(fontsize=8)

        # 9. Torques
        a = axs[2, 2]
        if log["dof_torque"] != []:
            a.plot(time, log["dof_torque"], label='Measured')
        a.set(xlabel='Time [s]', ylabel='Joint torque [Nm]', title='Torque')
        a.legend(fontsize=8)

        # Improve spacing and readability
        for ax in axs.flat:
            ax.tick_params(axis='both', labelsize=8)
            ax.title.set_fontsize(11)
            ax.xaxis.label.set_size(9)
            ax.yaxis.label.set_size(9)
            ax.grid(True, alpha=0.3)

        fig.suptitle('H2O - H1 Simulation Monitoring', fontsize=16)
        fig.tight_layout(rect=[0, 0, 1, 0.97], h_pad=3.0, w_pad=2.5)

        # Save high-resolution figure
        output_path = "bieu_do_mo_phong.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved simulation plots to: {output_path}", flush=True)

        plt.show()
        plt.close(fig)

    def print_rewards(self):
        print("Average rewards per second:")
        for key, values in self.rew_log.items():
            mean = np.sum(np.array(values)) / self.num_episodes
            print(f" - {key}: {mean}")
        print(f"Total number of episodes: {self.num_episodes}")
    
    def __del__(self):
        if self.plot_process is not None:
            self.plot_process.kill()