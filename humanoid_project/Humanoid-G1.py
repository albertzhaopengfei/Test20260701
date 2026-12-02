#!/usr/bin/env python3
"""
Unitree G1 人形机器人站立控制
使用 PD 控制器让 G1 保持站立姿势
"""

import mujoco
import mujoco.viewer
import numpy as np
import time
import os
import sys

# ==================== 模型路径配置 ====================
def find_g1_model():
    """查找 G1 模型文件"""
    home = os.path.expanduser('~')
    
    # 尝试多个可能的路径
    candidates = [
        os.path.join(home, 'mujoco_menagerie/unitree_g1/scene.xml'),
        os.path.join(home, 'mujoco_menagerie/unitree_g1/g1.xml'),
        os.path.join(home, 'mujoco_menagerie/unitree_g1/scene_29dof.xml'),
    ]
    
    for path in candidates:
        if os.path.exists(path):
            print(f"找到模型: {path}")
            return path
    
    print("未找到 G1 模型，请确认下载路径")
    return None


# ==================== PD 控制器 ====================
class G1Controller:
    def __init__(self, model_path=None):
        """初始化 G1 控制器"""
        
        if model_path is None:
            model_path = find_g1_model()
        
        if model_path is None:
            raise FileNotFoundError("找不到 G1 模型文件")
        
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        
        # 获取可控制的执行器数量
        self.nu = self.model.nu
        print(f"可控制的关节/执行器数量: {self.nu}")
        
        # 打印所有执行器名称（G1 通常有 29 个可控执行器）
        self.actuator_names = []
        for i in range(self.nu):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            if name is None:
                name = f"actuator_{i}"
            self.actuator_names.append(name)
            print(f"{i}: {name}")

        # MuJoCo 的 ctrl 索引是执行器索引，不一定等于 qpos[7+i]。
        # 这里显式建立 actuator -> joint qpos/qvel 的映射，避免动作控制到错误关节。
        self.actuator_joint_ids = self.model.actuator_trnid[:self.nu, 0].astype(int)
        self.actuator_qposadr = np.array(
            [self.model.jnt_qposadr[joint_id] for joint_id in self.actuator_joint_ids],
            dtype=int,
        )
        self.actuator_qveladr = np.array(
            [self.model.jnt_dofadr[joint_id] for joint_id in self.actuator_joint_ids],
            dtype=int,
        )
        self.actuator_ctrllimited = self.model.actuator_ctrllimited[:self.nu].astype(bool)
        self.actuator_ctrlrange = self.model.actuator_ctrlrange[:self.nu].copy()
        
        # ========== PD 增益设置 ==========
        # 初始化基础增益
        #self.kp = np.full(self.nu, 1)
        #self.kd = np.full(self.nu, 0.05)
        
        # 踝关节的 KP 和 KD 全设为 0（不产生主动力矩）
        self.kp = np.full(self.nu, 30.0)
        self.kd = np.full(self.nu, 0.05)
        
        # 关键：踝关节不控制
        for i, name in enumerate(self.actuator_names):
            if 'ankle' in name.lower():
                self.kp[i] = 0.0  # 无比例控制
                self.kd[i] = 0.0  # 无微分控制
                print(f"踝关节 {name} 已禁用控制 (kp=0, kd=0)")
        
        
        """
        # 根据关节类型设置不同的增益
        for i, name in enumerate(self.actuator_names):
            # 髋关节 - 需要大力矩
            if 'hip' in name.lower():
                self.kp[i] = 1.0
                self.kd[i] = 0.0
            # 膝关节 - 支撑身体
            elif 'knee' in name.lower():
                self.kp[i] = 1.0
                self.kd[i] = 0.0
        """
        
        # 目标姿态
        self.target_qpos = None
        
        print(f"\n模型信息:")
        print(f"  - 执行器数量: {self.nu}")
        print(f"  - 关节数量: {self.model.njnt}")
        print(f"  - Keyframe 数量: {self.model.nkey}")
        
        self.find_joint_qpos_indices()
        self.list_all_geoms()
    
    def list_all_geoms(self):
        """打印模型中所有的 geom 名称"""
        print("\n========== 模型中所有的 Geom ==========")
        geom_names = []
        for i in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i)
            if name:
                geom_names.append(name)
                print(f"  Geom {i}: {name}")
        print(f"总共 {len(geom_names)} 个 geom\n")
        return geom_names

    def get_actuator_qpos(self):
        """Return joint positions in actuator/control order."""
        return self.data.qpos[self.actuator_qposadr].copy()

    def get_actuator_qvel(self):
        """Return joint velocities in actuator/control order."""
        return self.data.qvel[self.actuator_qveladr].copy()

    def set_actuator_qpos(self, actuator_qpos):
        """Set actuated joint positions from values in actuator/control order."""
        self.data.qpos[self.actuator_qposadr] = actuator_qpos

    def apply_joint_actions(self, target_qpos=None):
        """Send desired joint angles to MuJoCo position actuators."""
        action = self.target_qpos if target_qpos is None else target_qpos
        action = action.copy()
        limited = self.actuator_ctrllimited
        action[limited] = np.clip(
            action[limited],
            self.actuator_ctrlrange[limited, 0],
            self.actuator_ctrlrange[limited, 1],
        )
        self.data.ctrl[:] = action
        return action

    def apply_pd_control(self, max_torque=100):
        """Compatibility wrapper: G1 uses position actuators, so ctrl is target angle."""
        current_qpos = self.get_actuator_qpos()
        error = self.target_qpos - current_qpos
        action = self.apply_joint_actions()
        return error, action
    
    def find_joint_qpos_indices(self):
        """
        打印所有关节的名称及其在 qpos 数组中的索引，并找出膝关节和髋关节的索引
        """
        print("\n========== 关节索引映射表 ==========")
        joint_qpos_map = {}
        for i in range(self.model.njnt):  # njnt = number of joints
            # 1. 获取关节名称
            joint_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)

            if joint_name is not None:
                # 2. 获取该关节在 qpos 数组中的起始索引（核心API）
                qpos_start_idx = self.model.jnt_qposadr[i]

                # 记录到字典里，方便后面查找
                joint_qpos_map[joint_name] = qpos_start_idx
                print(f"关节 '{joint_name}' (ID: {i}) -> qpos 索引: {qpos_start_idx}")

        # 特别关注膝关节和髋关节
        print("\n========== 关键关节索引 ==========")
        knee_joints = ['knee', 'left_knee', 'right_knee', 'l_knee', 'r_knee']
        hip_joints = ['hip', 'left_hip', 'right_hip', 'l_hip', 'r_hip']

        for name, idx in joint_qpos_map.items():
            lower_name = name.lower()
            if any(k in lower_name for k in knee_joints):
                print(f"✅ 膝关节 '{name}' 的 qpos 索引是: {idx}")
            if any(h in lower_name for h in hip_joints):
                print(f"✅ 髋关节 '{name}' 的 qpos 索引是: {idx}")
        print("=" * 35 + "\n")

        return joint_qpos_map
    
    def set_standing_pose(self):
        """设置站姿目标 = keyframe 0 的原始角度（不做任何额外修正）"""
        
        if self.model.nkey > 0:
            # 重置到 keyframe 0
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
            
            # 目标姿态 = 当前关节角度（不做任何修改）
            self.target_qpos = self.get_actuator_qpos()
            
            print("使用 keyframe 0 原始站姿作为目标")
            print(f"左膝角度: {self.target_qpos[10]:.3f} rad")
            print(f"右膝角度: {self.target_qpos[16]:.3f} rad")
        else:
            self.target_qpos = self.get_actuator_qpos()
    
    def set_standing_pose3(self):
        """设置 G1 站立姿势 - 重心前移版"""
        
        # 加载 keyframe 0 作为基础
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
            self.target_qpos = self.get_actuator_qpos()
            print("使用 keyframe 0 作为基础")
        else:
            self.target_qpos = self.get_actuator_qpos()
        
        # ========== 1. 膝关节微屈 ==========
        self.target_qpos[10] = 0.4   # left_knee
        self.target_qpos[16] = 0.4   # right_knee
        
        # ========== 2. 髋关节：让大腿向前摆（重心前移的关键） ==========
        # 负值 = 大腿向前摆动，重心前移
        self.target_qpos[7] = -0.35   # left_hip_pitch (增大负值)
        self.target_qpos[13] = -0.35  # right_hip_pitch
        
        # ========== 3. 骨盆/躯干前倾 ==========
        # waist_pitch_joint 控制躯干前后倾斜（索引 21）
        self.target_qpos[21] = 0.3   # 躯干前倾 0.15弧度（约8.6度）
        
        # ========== 4. 踝关节：保持脚掌放平 ==========
        self.target_qpos[11] = 0.1   # left_ankle
        self.target_qpos[17] = 0.1   # right_ankle
        
        # ========== 5. 同时更新实际状态 ==========
        self.set_actuator_qpos(self.target_qpos)
        
        # 降低骨盆高度，降低重心
        self.data.qpos[2] = 0.65
        
        # 重新计算物理状态
        mujoco.mj_forward(self.model, self.data)
        
        # 验证重心位置
        com = self.data.subtree_com[1]
        print(f"质心位置: x={com[0]:.3f}, z={com[2]:.3f}")
        
        # 获取脚的位置
        try:
            left_foot = self.data.geom_xpos[self.model.geom('left_foot').id]
            right_foot = self.data.geom_xpos[self.model.geom('right_foot').id]
            foot_center_x = (left_foot[0] + right_foot[0]) / 2
            print(f"双脚中心 X: {foot_center_x:.3f}")
            print(f"重心偏移: {com[0] - foot_center_x:.3f}")
            if com[0] < foot_center_x:
                print("⚠️ 警告：重心仍然偏后！")
        except:
            pass
    
    def set_standing_pose2(self):
        """设置 G1 站立姿势 - 修正版"""
        
        # 加载 keyframe 0 作为基础
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
            self.target_qpos = self.get_actuator_qpos()
            print("使用 keyframe 0 作为基础")
        else:
            self.target_qpos = self.get_actuator_qpos()
        
        # ========== 修正关节角度 ==========
        # 膝关节微屈（0.3弧度 ≈ 17度）
        knee_indices = [10, 16]  # left_knee, right_knee
        for idx in knee_indices:
            self.target_qpos[idx] = 0.3
        
        # 髋关节俯仰（负值让大腿稍微前摆，重心前移）
        hip_indices = [7, 13]  # left_hip_pitch, right_hip_pitch
        for idx in hip_indices:
            self.target_qpos[idx] = -0.15
        
        # 踝关节放平
        ankle_indices = [11, 17]  # left_ankle_pitch, right_ankle_pitch
        for idx in ankle_indices:
            self.target_qpos[idx] = 0.05
        
        # 同时更新实际状态
        self.set_actuator_qpos(self.target_qpos)
        
        # 降低骨盆高度，降低重心
        self.data.qpos[2] = 0.75
        
        # 验证脚的位置
        mujoco.mj_forward(self.model, self.data)
        try:
            left_foot = self.data.geom_xpos[self.model.geom('left_foot').id][2]
            right_foot = self.data.geom_xpos[self.model.geom('right_foot').id][2]
            print(f"左脚高度: {left_foot:.3f}, 右脚高度: {right_foot:.3f}")
        except:
            pass
        
        print(f"修正完成: 左膝={self.target_qpos[10]:.3f}, 右膝={self.target_qpos[16]:.3f}")
    
    def set_standing_pose1(self):
        """设置 G1 站立姿势"""
        
        # 检查是否有 keyframe
        if self.model.nkey > 0:
            print(f"找到 {self.model.nkey} 个 keyframe")
            
            # 打印所有 keyframe 信息
            for kf in range(self.model.nkey):
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_KEY, kf)
                print(f"  Keyframe {kf}: {name}")
            
            # 使用 keyframe 0（通常是站立姿势）
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
            self.target_qpos = self.get_actuator_qpos()
            print("\n使用 keyframe 0 作为站姿目标")
            
            # 验证脚的高度
            try:
                # G1 的脚部 geom 名称可能是 foot_left/foot_right
                foot_names = ['foot_left', 'foot_right', 'l_foot', 'r_foot', 'left_foot', 'right_foot']
                for name in foot_names:
                    try:
                        foot = self.data.geom_xpos[self.model.geom(name).id][2]
                        print(f"{name} 高度: {foot:.3f}")
                    except:
                        pass
            except:
                pass
        else:
            # 没有 keyframe，使用当前姿势
            print("模型无 keyframe，使用当前姿势")
            self.target_qpos = self.get_actuator_qpos()
        
        print(f"躯干高度: {self.data.qpos[2]:.3f}")
        # 假设你找到的膝关节索引是 13 和 19
        print(f"初始右膝目标角度: {self.target_qpos[7]}")
        print(f"初始左膝目标角度: {self.target_qpos[10]}")
        # 打印这些角度的度数
        print(f"右膝角度 (度): {self.target_qpos[7] / np.pi * 180}")
        print(f"右膝角度 (度): {self.target_qpos[10] / np.pi * 180}")
    
    def pd_control(self):
        """执行 PD 控制"""
        current_qpos = self.get_actuator_qpos()
        current_qvel = self.get_actuator_qvel()
        error = self.target_qpos - current_qpos
        
        # 临时调试：打印前几个关节的误差
        if int(self.data.time * 10) % 50 == 0:
            print(f"\n时间: {self.data.time:.2f}s")
            for i in range(min(5, self.nu)):
                print(f"  关节{i}: error={error[i]:.6f} rad, torque={self.data.ctrl[i]:.2f}")
        
        torque = self.kp * error - self.kd * current_qvel
        
    
        #torque = self.kp * error - self.kd * current_qvel
        self.apply_joint_actions()
    
    def run6(self, duration=15.0):
        # 只调用一次 set_standing_pose，它会同时设置 data 和 target_qpos
        self.set_standing_pose()
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            while viewer.is_running() and self.data.time < duration:
                # PD 控制
                current_qpos = self.get_actuator_qpos()
                current_qvel = self.get_actuator_qvel()
                error = self.target_qpos - current_qpos
                torque = self.kp * error - self.kd * current_qvel
                self.apply_joint_actions()
                
                mujoco.mj_step(self.model, self.data)
                viewer.sync()
                time.sleep(self.model.opt.timestep)
    
    def run5(self, duration=15.0):
        # 重置到初始状态
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        
        # 保存初始关节角度
        start_qpos = self.get_actuator_qpos()
        
        # ========== 阶段 1: 中间姿态（安全过渡） ==========
        # 不要一下子跳到 0.3，先跳到一个微小的角度
        mid_target = start_qpos.copy()
        mid_target[10] = 0.05   # left_knee (从 0 到 0.05)
        mid_target[16] = 0.05   # right_knee
        mid_target[7] = -0.05   # left_hip_pitch (从 0 到 -0.05)
        mid_target[13] = -0.05  # right_hip_pitch
        mid_target[21] = 0.03   # waist_pitch (从 0 到 0.03)
        
        # ========== 阶段 2: 最终目标姿态 ==========
        final_target = start_qpos.copy()
        final_target[10] = 0.15   # 降低到 0.15 (原 0.3)
        final_target[16] = 0.15
        final_target[7] = -0.08  # 降低到 -0.08 (原 -0.15)
        final_target[13] = -0.08
        final_target[21] = 0.05   # 降低到 0.05 (原 0.1)
        final_target[11] = 0.02
        final_target[17] = 0.02
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            start_time = time.time()
            
            while viewer.is_running() and self.data.time < duration:
                t = self.data.time / 3.0  # 3 秒过渡
                
                if t < 0.5:
                    # 第一阶段 (0-1.5秒): 从初始姿态到中间姿态
                    t1 = t / 0.5  # 0→1
                    self.target_qpos = (1-t1) * start_qpos + t1 * mid_target
                else:
                    # 第二阶段 (1.5-3秒): 从中间姿态到最终姿态
                    t2 = (t - 0.5) / 0.5  # 0→1
                    self.target_qpos = (1-t2) * mid_target + t2 * final_target
                
                # PD 控制（回调增益，避免用力过猛）
                current_qpos = self.get_actuator_qpos()
                current_qvel = self.get_actuator_qvel()
                error = self.target_qpos - current_qpos
                torque = self.kp * error - self.kd * current_qvel
                self.apply_joint_actions()
                
                mujoco.mj_step(self.model, self.data)
                viewer.sync()
                time.sleep(self.model.opt.timestep)
    
    def run4(self, duration=15.0):
        # 1. 先重置到 keyframe 0
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        
        # 2. 保存初始关节角度
        start_qpos = self.get_actuator_qpos()
        initial_height = self.data.qpos[2]
        print(f"初始躯干高度: {initial_height:.3f}m")
        
        # 3. 定义最终的目标姿态（修正后的站姿）
        final_target = start_qpos.copy()
        
        # 根据你的关节索引修正
        final_target[10] = 0.3   # left_knee
        final_target[16] = 0.3   # right_knee
        final_target[7] = -0.15  # left_hip_pitch
        final_target[13] = -0.15 # right_hip_pitch
        final_target[21] = 0.1   # waist_pitch (躯干前倾)
        final_target[11] = 0.05  # left_ankle_pitch
        final_target[17] = 0.05  # right_ankle_pitch
        
        # 4. 可选：调整骨盆高度
        final_pelvis_height = 0.75
        self.data.qpos[2] = final_pelvis_height
        final_target_pelvis = final_pelvis_height
        
        print(f"目标姿态: 左膝={final_target[10]:.3f}, 右膝={final_target[16]:.3f}")
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            start_time = time.time()
            blending_duration = 2.0  # 2秒软启动
            step = 0
            
            while viewer.is_running() and self.data.time < duration:
                # 5. 软启动：前 blending_duration 秒内线性插值
                if self.data.time < blending_duration:
                    t = self.data.time / blending_duration  # 0 → 1
                    # 关节角度插值
                    self.target_qpos = (1-t) * start_qpos + t * final_target
                    # 骨盆高度插值
                    current_height = (1-t) * initial_height + t * final_pelvis_height
                    self.data.qpos[2] = current_height
                else:
                    self.target_qpos = final_target.copy()
                    self.data.qpos[2] = final_pelvis_height
                
                # 6. PD 控制
                current_qpos = self.get_actuator_qpos()
                current_qvel = self.get_actuator_qvel()
                error = self.target_qpos - current_qpos
                torque = self.kp * error - self.kd * current_qvel
                self.apply_joint_actions()
                mujoco.mj_step(self.model, self.data)
                viewer.sync()
                time.sleep(self.model.opt.timestep)
                
                # 8. 打印状态
                if step % 500 == 0:
                    com = self.data.subtree_com[1] if self.model.nbody > 1 else [0,0,0]
                    print(f"时间: {self.data.time:.2f}s | 躯干高: {self.data.qpos[2]:.2f}m | 质心 Z: {com[2]:.2f}")
                
                step += 1    
    
    def run3(self, duration=15.0):
        self.set_standing_pose()
        
        # 记录初始躯干俯仰角度
        initial_waist_pitch = self.target_qpos[21]
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            step = 0
            last_print = 0
            
            while viewer.is_running() and self.data.time < duration:
                # ========== 实时重心修正 ==========
                com = self.data.subtree_com[1]
                # 如果重心后移（x < 双脚中心），增加躯干前倾
                try:
                    left_foot = self.data.geom_xpos[self.model.geom('left_foot').id][2]
                    right_foot = self.data.geom_xpos[self.model.geom('right_foot').id][2]
                    foot_center_x = (left_foot[0] + right_foot[0]) / 2
                    
                    if com[0] < foot_center_x - 0.03:  # 重心偏后超过3cm
                        # 动态增加躯干前倾角度
                        correction = (foot_center_x - com[0]) * 2.0
                        waist_target = min(0.4, initial_waist_pitch + correction)
                        self.target_qpos[21] = waist_target
                        
                        if self.data.time - last_print > 1.0:
                            print(f"检测到重心偏后，调整躯干前倾至: {waist_target:.3f}")
                            last_print = self.data.time
                except:
                    pass
                
                # PD 控制
                current_qpos = self.get_actuator_qpos()
                current_qvel = self.get_actuator_qvel()
                error = self.target_qpos - current_qpos
                torque = self.kp * error - self.kd * current_qvel
                self.apply_joint_actions()
                
                mujoco.mj_step(self.model, self.data)
                viewer.sync()
                time.sleep(self.model.opt.timestep)
                step += 1
    
                # 在仿真循环中添加
                # 只打印躯干高度，不依赖脚部信息
                if step % 500 == 0:
                    com = self.data.subtree_com[1] if self.model.nbody > 1 else [0,0,0]
                    print(f"时间: {self.data.time:.2f}s | 躯干高度: {self.data.qpos[2]:.2f}m | 质心 Z: {com[2]:.2f}")
    
    def run1(self, duration=15.0):
        """运行仿真"""
        
        # 设置站立姿态
        self.set_standing_pose()
        
        print(f"\n开始仿真，时长: {duration} 秒")
        print("-" * 50)
        
        try:
            # 启动查看器
            with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
                step = 0
                
                while viewer.is_running() and self.data.time < duration:
                    # PD 控制
                    self.pd_control()
                    
                    # 步进仿真
                    mujoco.mj_step(self.model, self.data)
                    viewer.sync()
                    
                    # 控制速度
                    time.sleep(self.model.opt.timestep)
                    
                    # 打印状态
                    if step % 500 == 0:
                        height = self.data.qpos[2]
                        print(f"时间: {self.data.time:.2f}s | 躯干高度: {height:.2f}m")
                    
                    step += 1
                    
        except Exception as e:
            print(f"仿真出错: {e}")
            raise
        
        print("-" * 50)
        print("仿真完成")

    def run_wave(self, duration=20.0):
        # 先设置稳定站姿
        self.set_standing_pose()
        
        # 记录挥手起始时间
        wave_start_time = 1.0  # 3秒后开始挥手
        phase = 0.0
        wave_angle = 0.0
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            step = 0
            
            while viewer.is_running() and self.data.time < duration:
                # ========== 挥手逻辑 ==========
                if self.data.time >= wave_start_time:
                    # 计算挥手相位 (0-2π 循环)
                    t = self.data.time - wave_start_time
                    phase = t * 3 # 挥手速度 (3 rad/s ≈ 0.5 Hz)
                    wave_angle = 1 * np.sin(phase)  # 摆动幅度 ±0.5 rad (≈ ±28度)
                    
                    # 找到左右肩关节的 pitch 索引
                    left_shoulder_idx = None
                    right_shoulder_idx = None
                    
                    for i, name in enumerate(self.actuator_names):
                        if 'left_shoulder_pitch_joint' in name:
                            left_shoulder_idx = i
                        elif 'right_shoulder_pitch_joint' in name:
                            right_shoulder_idx = i
                            
                    # 躯干补偿：手臂抬起时，躯干略向后仰
                    for i, name in enumerate(self.actuator_names):
                        if 'waist_pitch_joint' in name:  # 躯干俯仰关节
                            # 补偿量：手臂角度 × 0.2
                            self.target_qpos[i] = 0.0 + wave_angle * 0.2
                    
                    # 应用挥手角度（在原目标基础上叠加）
                    if left_shoulder_idx is not None:
                        self.target_qpos[left_shoulder_idx] = wave_angle
                    if right_shoulder_idx is not None:
                        self.target_qpos[right_shoulder_idx] = -wave_angle  # 对侧同步
                
                # ========== PD 控制 ==========
                current_qpos = self.get_actuator_qpos()
                current_qvel = self.get_actuator_qvel()
                error = self.target_qpos - current_qpos
                torque = self.kp * error - self.kd * current_qvel
                self.apply_joint_actions()
                mujoco.mj_step(self.model, self.data)
                viewer.sync()
                time.sleep(self.model.opt.timestep)
                
                # 打印状态
                if step % 500 == 0:
                    print(f"时间: {self.data.time:.2f}s | 挥手角度: {wave_angle if self.data.time >= wave_start_time else 0:.3f} rad")
                
                step += 1

    def run(self, duration=30.0):
        self.set_standing_pose()
        
       
        self.kp = np.full(self.nu, 10.0)
        self.kd = np.full(self.nu, 0.05)
        
        step_start_time = 3.0
        step_frequency = 1.5
        step_amplitude = 0.4
        
        # 全身协同参数
        arm_swing = 0.20        # 手臂摆动幅度
        torso_tilt = 0.03       # 躯干侧倾幅度（重心转移）
        torso_pitch = 0.02      # 躯干俯仰幅度（前后补偿）
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            while viewer.is_running() and self.data.time < duration:
                t = self.data.time - step_start_time
                if t > 0:
                    phase = t * step_frequency * 2 * np.pi
                    swing = step_amplitude * np.sin(phase)
                    
                    # 判断哪条腿在前
                    left_front = swing > 0
                    right_front = swing < 0
                    
                    # 离地程度（0-1）
                    left_lift = max(0, swing / step_amplitude)
                    right_lift = max(0, -swing / step_amplitude)
                    
                    for i, name in enumerate(self.actuator_names):
                        # ========== 1. 髋关节前后摆动 ==========
                        if 'hip_pitch' in name:
                            if 'left' in name:
                                self.target_qpos[i] = -swing
                            elif 'right' in name:
                                self.target_qpos[i] = swing
                        
                        # ========== 2. 髋关节侧摆（重心转移） ==========
                        elif 'hip_roll' in name:
                            # 重心向支撑腿转移
                            if 'left' in name:
                                self.target_qpos[i] = -torso_tilt * (1 - left_lift)
                            elif 'right' in name:
                                self.target_qpos[i] = torso_tilt * (1 - right_lift)
                        
                        # ========== 3. 膝关节（配合踏步） ==========
                        elif 'knee' in name:
                            if 'left' in name:
                                self.target_qpos[i] = 0.30 + left_lift * 0.08
                            elif 'right' in name:
                                self.target_qpos[i] = 0.30 + right_lift * 0.08
                        
                        # ========== 4. 躯干侧倾（配合重心转移） ==========
                        elif 'waist_roll' in name:
                            # 躯干向支撑腿侧倾
                            if left_front:
                                self.target_qpos[i] = torso_tilt * 0.5
                            else:
                                self.target_qpos[i] = -torso_tilt * 0.5
                        
                        # ========== 5. 躯干俯仰（前后平衡） ==========
                        elif 'waist_pitch' in name:
                            # 前摆时躯干微前倾
                            self.target_qpos[i] = torso_pitch * (left_lift - right_lift)
                        
                        # ========== 6. 手臂摆动 ==========
                        elif 'shoulder_pitch' in name:
                            if 'left' in name:
                                self.target_qpos[i] = arm_swing * np.sin(phase)
                            elif 'right' in name:
                                self.target_qpos[i] = -arm_swing * np.sin(phase)
                        
                        # ========== 7. 肘关节（自然弯曲） ==========
                        elif 'elbow' in name:
                            self.target_qpos[i] = 0.1 + 0.05 * np.sin(phase)
                
                # PD 控制
                current_qpos = self.get_actuator_qpos()
                current_qvel = self.get_actuator_qvel()
                error = self.target_qpos - current_qpos
                torque = self.kp * error - self.kd * current_qvel
                self.apply_joint_actions()
                
                mujoco.mj_step(self.model, self.data)
                viewer.sync()
                time.sleep(self.model.opt.timestep)

    def run_temp_success(self, duration=30.0):
        self.set_standing_pose()
        
        # 先不要抬腿，只做重心转移 + 调整踝关节刚度
        # 观察机器人是否能在单腿支撑位置稳定
        
        # 参数
        transfer_amplitude = 0.06  # 增加到 0.06，让重心更大幅度转移
        transfer_frequency = 0.3   # 慢一点，给足调整时间
        

        self.kp = np.full(self.nu, 10.0)
        self.kd = np.full(self.nu, 0.05)
        
        # 关键：踝关节不控制
        for i, name in enumerate(self.actuator_names):
            if 'ankle' in name.lower():
                self.kp[i] = 0.0  # 无比例控制
                self.kd[i] = 0.05  # 无微分控制
                print(f"踝关节 {name} 已禁用控制 (kp=0, kd=0)")
        
        transfer_angle = 0.0
        
         # 动作阶段
        lift_start_time = 5.0
        lift_amplitude = 0.1  # 抬腿幅度（现在可以稍微大一点）

        # 激进的补偿参数
        torso_amplitude = 0.15   # 躯干前倾 0.15 rad (≈8.6度)
        arm_amplitude = 0.5      # 手臂前摆 0.5 rad (≈28度)
        hip_amplitude = 0.05     # 支撑腿后摆 0.08 rad
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            while viewer.is_running() and self.data.time < duration:
                t = self.data.time - 3.0
                if t > 0:
                    phase = t * transfer_frequency * 2 * np.pi
                    transfer_angle = transfer_amplitude * np.sin(phase)
                    
                    # 髋关节重心转移
                    for i, name in enumerate(self.actuator_names):
                        if 'left_hip_roll' in name:
                            self.target_qpos[i] = -transfer_angle
                        elif 'right_hip_roll' in name:
                            self.target_qpos[i] = transfer_angle
                    
                # ========== 抬腿 + 全身协调 ==========
                if self.data.time >= lift_start_time:
                    t_lift = self.data.time - lift_start_time
                    # 平滑抬腿
                    smooth = 0.5 * (1 - np.cos(min(t_lift / 1.5, 1.0) * np.pi))
                    #smooth = 1.0
                    current_lift = lift_amplitude * smooth
                    current_comp = torso_amplitude * smooth
                    current_hip = current_lift * hip_amplitude
                    
                    # 判断哪条腿抬
                    if transfer_angle > 0.03:  # 重心在右，抬左腿
                        for i, name in enumerate(self.actuator_names):
                            # 1. 抬左腿
                            if 'left_hip_pitch' in name:
                                self.target_qpos[i] = current_lift
                            #elif 'left_knee' in name:
                                self.target_qpos[i] = self.target_qpos[i]
                            
                            # 2. 躯干前倾（抵消后仰）
                            elif 'waist_pitch' in name:
                                self.target_qpos[i] = current_comp  # 躯干前倾
                            
                            # 3. 手臂前摆（进一步抵消后仰）
                            elif 'left_shoulder_pitch' in name:
                                self.target_qpos[i] = arm_amplitude * smooth
                            elif 'right_shoulder_pitch' in name:
                                self.target_qpos[i] = -arm_amplitude * smooth
                            
                            # 4. 支撑腿（右腿）向后微摆
                            elif 'right_hip_pitch' in name:
                                self.target_qpos[i] = current_hip
                                
                            # 支撑腿膝关节伸直
                            #elif 'right_knee' in name:
                            #    self.target_qpos[i] = 0.30
                    
                    elif transfer_angle < -0.03:  # 重心在左，抬右腿
                        for i, name in enumerate(self.actuator_names):
                            if 'right_hip_pitch' in name:
                                self.target_qpos[i] = -current_lift
                            #elif 'right_knee' in name:
                            #    self.target_qpos[i] = 0.40
                            elif 'waist_pitch' in name:
                                self.target_qpos[i] = current_comp
                            elif 'left_shoulder_pitch' in name:
                                self.target_qpos[i] = -arm_amplitude * smooth
                            elif 'right_shoulder_pitch' in name:
                                self.target_qpos[i] = arm_amplitude * smooth
                            elif 'left_hip_pitch' in name:
                                self.target_qpos[i] = current_hip
                            #elif 'left_knee' in name:
                            #    self.target_qpos[i] = 0.30
                
                # PD 控制
                current_qpos = self.get_actuator_qpos()
                current_qvel = self.get_actuator_qvel()
                error = self.target_qpos - current_qpos
                torque = self.kp * error - self.kd * current_qvel
                
                
                self.apply_joint_actions()
                
                mujoco.mj_step(self.model, self.data)
                viewer.sync()
                time.sleep(self.model.opt.timestep)

    def run_failureagain(self, duration=25.0):
        self.set_standing_pose()
        
        # 时间参数
        transfer_start_time = 3.0
        lift_start_time = 8.0
        
        # 重心转移参数
        transfer_amplitude = 0.05
        transfer_frequency = 0.3   # 降低到 0.3 Hz，给更多转移时间
        
        # 抬腿参数（极小）
        lift_amplitude = 0.003
        
        # 降低 KP
        base_kp = 22.0
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            while viewer.is_running() and self.data.time < duration:
                
                # ========== 重心转移 ==========
                if self.data.time >= transfer_start_time:
                    t = self.data.time - transfer_start_time
                    # 使用梯形波而非正弦波，让重心"停在"一侧更久
                    period = 1.0 / transfer_frequency
                    phase = (t % period) / period  # 0→1
                    
                    if phase < 0.25:
                        transfer_angle = transfer_amplitude * (phase / 0.25)  # 上升
                    elif phase < 0.75:
                        transfer_angle = transfer_amplitude  # 停在最大值
                    else:
                        transfer_angle = transfer_amplitude * (1 - (phase - 0.75) / 0.25)  # 下降
                    
                    # 应用重心转移
                    for i, name in enumerate(self.actuator_names):
                        if 'left_hip_roll' in name:
                            self.target_qpos[i] = -transfer_angle
                        elif 'right_hip_roll' in name:
                            self.target_qpos[i] = transfer_angle
                
                # ========== 抬腿（只在重心完全到位后） ==========
                if self.data.time >= lift_start_time:
                    # 只在重心完全转移到一侧时抬腿（transfer_angle > 0.03）
                    if transfer_angle > 0.03:
                        # 重心在右侧，抬左腿
                        for i, name in enumerate(self.actuator_names):
                            if 'left_hip_pitch' in name:
                                self.target_qpos[i] = -lift_amplitude
                            elif 'left_knee' in name:
                                self.target_qpos[i] = 0.42  # 膝关节弯曲
                    elif transfer_angle < -0.03:
                        # 重心在左侧，抬右腿
                        for i, name in enumerate(self.actuator_names):
                            if 'right_hip_pitch' in name:
                                self.target_qpos[i] = -lift_amplitude
                            elif 'right_knee' in name:
                                self.target_qpos[i] = 0.42
                    else:
                        # 重心居中时，恢复站立姿态
                        for i, name in enumerate(self.actuator_names):
                            if 'hip_pitch' in name:
                                self.target_qpos[i] = -0.15
                            elif 'knee' in name:
                                self.target_qpos[i] = 0.35
                
                # ========== PD 控制 ==========
                current_qpos = self.get_actuator_qpos()
                current_qvel = self.get_actuator_qvel()
                error = self.target_qpos - current_qpos
                torque = self.kp * error - self.kd * current_qvel
                self.apply_joint_actions()
                
                mujoco.mj_step(self.model, self.data)
                viewer.sync()
                time.sleep(self.model.opt.timestep)

    def run_failure2(self, duration=25.0):
        self.set_standing_pose()
        
        # 分阶段执行
        transfer_start_time = 1.0
        lift_start_time = 5.0  # 推迟到8秒，给更多稳定时间
        
        # 重心转移参数
        transfer_amplitude = 0.03  # 降低到 0.03
        transfer_frequency = 0.4  # 降低到 0.4 Hz（更慢）
        transfer_angle = 0.0
        
        # 抬腿参数（进一步降低）
        lift_amplitude = 0.01     # 降低到 0.005 rad（约0.3度）
        
        # 降低 KP 以提高柔顺性
        base_kp = 5.0             # 从 30 降到 25
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            while viewer.is_running() and self.data.time < duration:
                
                # ========== 重心转移 ==========
                if self.data.time >= transfer_start_time:
                    t = self.data.time - transfer_start_time
                    phase = t * transfer_frequency * 2 * np.pi
                    transfer_angle = transfer_amplitude * np.sin(phase)
                    
                    for i, name in enumerate(self.actuator_names):
                        if 'left_hip_roll' in name:
                            self.target_qpos[i] = -transfer_angle
                        elif 'right_hip_roll' in name:
                            self.target_qpos[i] = transfer_angle
                
                # ========== 抬腿（伴随髋关节前摆补偿） ==========
                if self.data.time >= lift_start_time:
                    t = self.data.time - lift_start_time
                    phase = t * transfer_frequency * 2 * np.pi
                    transfer_angle = transfer_amplitude * np.sin(phase)
                    
                    # 只在重心完全转移时抬腿（相位峰值）
                    if abs(transfer_angle) > 0.025:
                        for i, name in enumerate(self.actuator_names):
                            # 抬腿侧：髋关节向前摆动（补偿重心后移）
                            if transfer_angle > 0 and 'left_hip_pitch' in name:
                                self.target_qpos[i] = -lift_amplitude * 2  # 前摆
                            elif transfer_angle < 0 and 'right_hip_pitch' in name:
                                self.target_qpos[i] = -lift_amplitude * 2
                            
                            # 支撑腿：髋关节向后微小摆动（平衡）
                            if transfer_angle > 0 and 'right_hip_pitch' in name:
                                self.target_qpos[i] = lift_amplitude
                            elif transfer_angle < 0 and 'left_hip_pitch' in name:
                                self.target_qpos[i] = lift_amplitude
                            
                            # 膝关节：抬腿侧弯曲，支撑腿伸直
                            if transfer_angle > 0 and 'left_knee' in name:
                                self.target_qpos[i] = 0.4
                            elif transfer_angle < 0 and 'right_knee' in name:
                                self.target_qpos[i] = 0.4
                            elif transfer_angle > 0 and 'right_knee' in name:
                                self.target_qpos[i] = 0.3
                            elif transfer_angle < 0 and 'left_knee' in name:
                                self.target_qpos[i] = 0.3
                
                # ========== 动态 KP ==========
                current_amplitude = abs(transfer_angle) + lift_amplitude
                adaptive_kp = base_kp - current_amplitude * 100
                #adaptive_kp = base_kp
                adaptive_kp = np.clip(adaptive_kp, 1, 50)
                self.kp = np.full(self.nu, adaptive_kp)
                
                # PD 控制
                current_qpos = self.get_actuator_qpos()
                current_qvel = self.get_actuator_qvel()
                error = self.target_qpos - current_qpos
                torque = self.kp * error - self.kd * current_qvel
                self.apply_joint_actions()
                
                mujoco.mj_step(self.model, self.data)
                viewer.sync()
                time.sleep(self.model.opt.timestep)

    def run_liftfailure(self, duration=25.0):
        # 使用稳定站姿（不做额外调整）
        self.set_standing_pose()
        
        # 动作参数
        transfer_start_time = 1.0   # 3秒后开始重心转移
        lift_start_time = 3.0       # 6秒后开始尝试抬腿
        
        # 重心转移参数（你已经验证稳定的）
        transfer_amplitude = 0.04   # 重心转移幅度
        transfer_frequency = 0.6    # 重心转移频率
        transfer_angle = 0.0
        
        # 抬腿参数（从极小开始）
        lift_amplitude = 0.01       # 抬腿幅度 ±0.02 rad (约 ±1.1度)
        
        # 动态 KP（动作越大，KP 越小）
        base_kp = 5.0
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            step = 0
            last_print_time = 0
            
            while viewer.is_running() and self.data.time < duration:
                
                # ========== 1. 重心转移 ==========
                if self.data.time >= transfer_start_time:
                    t = self.data.time - transfer_start_time
                    phase = t * transfer_frequency * 2 * np.pi
                    transfer_angle = transfer_amplitude * np.sin(phase)
                    
                    # 髋关节侧摆（重心转移）
                    for i, name in enumerate(self.actuator_names):
                        if 'left_hip_roll_joint' in name or 'left_hip_x' in name:
                            self.target_qpos[i] = -transfer_angle
                        elif 'right_hip_roll_joint' in name or 'right_hip_x' in name:
                            self.target_qpos[i] = transfer_angle
                
                # ========== 2. 抬腿（在重心转移的基础上） ==========
                if self.data.time >= lift_start_time:
                    t = self.data.time - lift_start_time
                    phase = t * transfer_frequency * 2 * np.pi
                    transfer_angle = transfer_amplitude * np.sin(phase)
                    
                    # 抬腿相位：当重心转移到一侧时，抬起对侧腿
                    # 使用方波或正弦波的绝对值来决定抬腿时机
                    lift_signal = np.sin(phase)
                    
                    for i, name in enumerate(self.actuator_names):
                        # 重心在右侧时（transfer_angle > 0），抬左腿
                        if transfer_angle > 0.02 and 'left_hip_pitch_joint' in name:
                            # 髋关节俯仰（负值 = 抬腿向前）
                            self.target_qpos[i] = -lift_amplitude * lift_signal
                        # 重心在左侧时（transfer_angle < -0.02），抬右腿
                        elif transfer_angle < -0.02 and 'right_hip_pitch_joint' in name:
                            self.target_qpos[i] = -lift_amplitude * lift_signal
                        
                        # 可选：膝关节配合（微微弯曲）
                        if transfer_angle > 0.02 and 'left_knee_joint' in name:
                            self.target_qpos[i] = 0.35 + lift_amplitude * 0.5
                        elif transfer_angle < -0.02 and 'right_knee_joint' in name:
                            self.target_qpos[i] = 0.35 + lift_amplitude * 0.5
                
                # ========== 3. 动态调整 KP ==========
                current_amplitude = abs(transfer_angle) + lift_amplitude
                adaptive_kp = base_kp - current_amplitude * 100
                adaptive_kp = np.clip(adaptive_kp, 1, 50)
                self.kp = np.full(self.nu, adaptive_kp)
                
                # ========== 4. PD 控制 ==========
                current_qpos = self.get_actuator_qpos()
                current_qvel = self.get_actuator_qvel()
                error = self.target_qpos - current_qpos
                torque = self.kp * error - self.kd * current_qvel
                self.apply_joint_actions()
                mujoco.mj_step(self.model, self.data)
                viewer.sync()
                time.sleep(self.model.opt.timestep)
                
                step += 1

    def run_gravitymove(self, duration=20.0):
        # 先设置稳定站姿
        self.set_standing_pose()
        
        # 降低重心，增加稳定性
        #self.data.qpos[2] = 0.70
        #self.target_qpos[2] = 0.70
        
        # 重心转移参数
        transfer_start_time = 1.0  # 3秒后开始
        amplitude = 0.05 # 初始幅度 ±0.05 rad (约 ±3度)
        frequency = 0.8   # 1 Hz (每秒一个周期)
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            step = 0
            
            while viewer.is_running() and self.data.time < duration:
                
                # ========== 重心转移逻辑 ==========
                if self.data.time >= transfer_start_time:
                    t = self.data.time - transfer_start_time
                    phase = t * frequency * 2 * np.pi  # 完整周期
                    transfer_angle = amplitude * np.sin(phase)
                    
                    # 方法1：通过髋关节侧摆转移重心
                    for i, name in enumerate(self.actuator_names):
                        # 左右髋关节侧摆（hip_roll 或 hip_x）
                        if 'left_hip_roll' in name or 'left_hip_x' in name:
                            self.target_qpos[i] = -transfer_angle  # 左髋向左倾
                        elif 'right_hip_roll' in name or 'right_hip_x' in name:
                            self.target_qpos[i] = transfer_angle   # 右髋向右倾
                        
                        # 可选：躯干反向补偿（保持上身直立）
                        elif 'waist_roll' in name or 'abdomen_x' in name:
                            self.target_qpos[i] = -transfer_angle * 0.5  # 轻微反向
                    
                    # 打印状态
                    if int(t * 10) % 20 == 0:
                        com = self.data.subtree_com[1]
                        print(f"时间: {self.data.time:.2f}s | 重心转移: {transfer_angle:.3f} rad | 质心X: {com[0]:.3f}m")
                
                # ========== PD 控制（降低 KP 以适应动作） ==========
                current_qpos = self.get_actuator_qpos()
                current_qvel = self.get_actuator_qvel()
                error = self.target_qpos - current_qpos
                torque = self.kp * error - self.kd * current_qvel
                self.apply_joint_actions()
                
                mujoco.mj_step(self.model, self.data)
                viewer.sync()
                time.sleep(self.model.opt.timestep)
                step += 1

# ==================== 主函数 ====================
def main():
    try:
        controller = G1Controller()
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)
    
    controller.run(duration=15.0)


if __name__ == "__main__":
    main()
