#!/usr/bin/env python3
"""
人形机器人站立控制 - MuJoCo 仿真
使用 PD 控制器让机器人保持站立姿势
"""

import mujoco
import mujoco.viewer
import numpy as np
import time
import os
import sys

# ==================== 自动查找模型文件 ====================
def find_humanoid_model():
    """自动查找 humanoid.xml 文件路径"""
    
    candidates = []
    
    # 1. 从 conda 环境查找
    conda_prefix = os.environ.get('CONDA_PREFIX', '')
    if conda_prefix:
        candidates.extend([
            os.path.join(conda_prefix, 'share', 'mujoco', 'model', 'humanoid.xml'),
            os.path.join(conda_prefix, 'lib', 'python3.10', 'site-packages', 'mujoco', 'model', 'humanoid.xml'),
        ])
    
    # 2. 从用户目录查找
    home = os.path.expanduser('~')
    candidates.extend([
        os.path.join(home, '.mujoco', 'mujoco210', 'model', 'humanoid.xml'),
        os.path.join(home, 'miniconda3', 'envs', 'humanoid', 'share', 'mujoco', 'model', 'humanoid.xml'),
        os.path.join(home, 'miniconda3', 'envs', 'humanoid', 'lib', 'python3.10', 'site-packages', 'mujoco', 'model', 'humanoid.xml'),
    ])
    
    for path in candidates:
        if os.path.exists(path):
            return path
    
    # 最后手段
    import subprocess
    try:
        result = subprocess.run(
            ['find', home, '-name', 'humanoid.xml', '-path', '*mujoco*', '-type', 'f'],
            capture_output=True, text=True, timeout=30
        )
        paths = result.stdout.strip().split('\n')
        for path in paths:
            if path and os.path.exists(path):
                return path
    except:
        pass
    
    return None


# ==================== PD 控制器 ====================
class HumanoidController:
    def __init__(self, model_path=None):
        """初始化控制器"""
        
        if model_path is None:
            model_path = find_humanoid_model()
        
        if model_path is None:
            raise FileNotFoundError("找不到 humanoid.xml 模型文件")
        
        print(f"加载模型: {model_path}")
        
        #model_path = os.path.expanduser("~/mujoco_menagerie/unitree_g1/scene.xml")
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        
        # 获取执行器数量
        self.nu = self.model.nu
        print(f"可控制的关节/执行器数量: {self.nu}")
        
        # 打印所有执行器名称
        self.actuator_names = []
        for i in range(self.nu):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            self.actuator_names.append(name)
            print(f"{i}: {name}")
        
        # PD 参数初始化
        self.kp = np.full(self.nu, 200.0)
        self.kd = np.full(self.nu, 20.0)
        
        # 为关键关节设置更高增益
        for i, name in enumerate(self.actuator_names):
            if 'hip_z' in name:        # 髋关节俯仰（对抗前倾）
                self.kp[i] = 800.0
                self.kd[i] = 80.0
            elif 'hip_x' in name:      # 髋关节侧摆（对抗侧倾）
                self.kp[i] = 600.0
                self.kd[i] = 60.0
            elif 'knee' in name:       # 膝关节（缓冲支撑）
                self.kp[i] = 400.0
                self.kd[i] = 40.0
            elif 'ankle_y' in name:    # 踝关节俯仰（关键！）
                self.kp[i] = 1000.0    # 大幅提高
                self.kd[i] = 100.0
            elif 'ankle_x' in name:    # 踝关节侧摆
                self.kp[i] = 600.0
                self.kd[i] = 60.0
            elif 'abdomen' in name:    # 腹部
                self.kp[i] = 300.0
                self.kd[i] = 30.0
            else:
                self.kp[i] = 200.0
                self.kd[i] = 20.0
            
            print(f"{name}: kp={self.kp[i]}, kd={self.kd[i]}")
        
        # 目标姿态
        self.target_qpos = None
        
        print(f"模型信息:")
        print(f"  - 关节数: {self.model.njnt}")
        print(f"  - 控制输入数: {self.model.nu}")
    
    def set_symmetric_stand(self):
        """手动设置完全对称的站姿"""
        
        # 重置到初始状态
        mujoco.mj_resetData(self.model, self.data)
        
        # 完全对称的关节角度（弧度）
        # 索引: 0-2: 腹部, 3-8: 右腿, 9-14: 左腿, 15-20: 上肢
        symmetric_qpos = np.array([
            0.0, 0.0, 0.0,           # abdomen_z, abdomen_y, abdomen_x (躯干中立)
            # 右腿 (索引3-8)
            0.1,    # hip_x_right (侧摆，微向外)
            -0.2,   # hip_z_right (俯仰，膝盖向前微屈)
            0.0,    # hip_y_right (旋转，中立)
            0.4,    # knee_right (膝关节微屈)
            0.05,   # ankle_y_right (踝关节前后放平)
            0.05,   # ankle_x_right (踝关节侧摆放平)
            # 左腿 (索引9-14) - 与右腿对称
            0.1,    # hip_x_left
            -0.2,   # hip_z_left
            0.0,    # hip_y_left
            0.4,    # knee_left
            0.05,   # ankle_y_left
            0.05,   # ankle_x_left
            # 上肢 (索引15-20)
            0.0, 0.0, 0.0,   # 肩关节
            0.0, 0.0, 0.0,   # 肘关节
        ])
        
        # 确保长度匹配
        if len(symmetric_qpos) != self.nu:
            print(f"警告: 目标姿态长度({len(symmetric_qpos)}) != 执行器数量({self.nu})")
            return
        
        # 同时更新实际状态和目标状态
        self.data.qpos[7:7+self.nu] = symmetric_qpos
        self.target_qpos = symmetric_qpos.copy()
        
        # 降低躯干高度，增加稳定性
        self.data.qpos[2] = 0.85
        
        # 重新计算物理状态
        mujoco.mj_forward(self.model, self.data)
        
        # 验证
        left_foot = self.data.geom_xpos[self.model.geom('foot1_left').id]
        right_foot = self.data.geom_xpos[self.model.geom('foot1_right').id]
        com = self.data.subtree_com[1]
        
        print("完全对称站姿设置完成:")
        print(f"  左脚位置: x={left_foot[0]:.3f}, z={left_foot[2]:.3f}")
        print(f"  右脚位置: x={right_foot[0]:.3f}, z={right_foot[2]:.3f}")
        print(f"  质心位置: x={com[0]:.3f}, z={com[2]:.3f}")
        
    def set_crouch_pose(self):
        """设置一个低重心的蹲姿（更稳定）"""
        
        # 先设置双腿站姿
        self.set_standing_pose()
        
        # 降低躯干高度（修改 qpos[2]）
        self.data.qpos[2] = 0.8  # 从原来的 ~1.22 降到 0.8
        self.target_qpos[2] = 0.8
        
        # 增大膝关节弯曲
        for i, name in enumerate(self.actuator_names):
            if 'knee' in name:
                self.target_qpos[i] = 0.6  # 更大的弯曲
                self.data.qpos[7+i] = 0.6
        
        print("已切换到蹲姿（重心降低）")
    
    def set_standing_pose(self):
        """设置一个粗略但可实现的站姿目标"""
        
        # 加载 keyframe 1 作为基础
        mujoco.mj_resetDataKeyframe(self.model, self.data, 1)
        
        # 获取当前关节角度
        current_qpos = self.data.qpos[7:7+self.nu].copy()
        
        # ========== 只做最基本的对称调整 ==========
        # 右腿 (3-8)，左腿 (9-14)
        current_qpos[9] = current_qpos[3]   # hip_x
        current_qpos[10] = current_qpos[4]  # hip_z  
        current_qpos[11] = -current_qpos[5] # hip_y
        
        current_qpos[12] = current_qpos[6]  # knee
        current_qpos[13] = current_qpos[7]  # ankle_y
        current_qpos[14] = current_qpos[8]  # ankle_x
        
        # ========== 降低躯干让脚落地 ==========
        self.data.qpos[2] = 0.7  # 降低骨盆
        
        # 应用
        self.data.qpos[7:7+self.nu] = current_qpos
        self.target_qpos = current_qpos.copy()
        
        # 关键：让仿真跑几步，让物理引擎自动调整到稳定状态
        print("预仿真 0.5 秒，让物理引擎稳定...")
        for _ in range(100):  # 0.5秒 (100 * 0.005)
            mujoco.mj_step(self.model, self.data)
        
        # 把稳定后的状态作为目标
        self.target_qpos = self.data.qpos[7:7+self.nu].copy()
        print(f"稳定后躯干高度: {self.data.qpos[2]:.3f}")
        
        left_foot = self.data.geom_xpos[self.model.geom('foot1_left').id][2]
        right_foot = self.data.geom_xpos[self.model.geom('foot1_right').id][2]
        print(f"稳定后脚的高度: 左脚={left_foot:.3f}, 右脚={right_foot:.3f}")
    
    def set_standing_pose4(self):
        """从 keyframe 1 构造双腿站姿（确保双脚着地）"""
        
        # 加载 keyframe 1 作为基础
        mujoco.mj_resetDataKeyframe(self.model, self.data, 1)
        
        # 获取当前关节角度
        current_qpos = self.data.qpos[7:7+self.nu].copy()
        
        # ========== 1. 双腿对称（髋关节） ==========
        # 右腿 (3-8)，左腿 (9-14)
        current_qpos[9] = current_qpos[3]   # hip_x
        current_qpos[10] = current_qpos[4]  # hip_z
        current_qpos[11] = -current_qpos[5] # hip_y
        
        # ========== 2. 膝关节对称并微屈 ==========
        current_qpos[12] = current_qpos[6]  # knee_left = knee_right
        # 确保膝关节有足够弯曲，降低重心
        current_qpos[6] = 0.5   # right knee
        current_qpos[12] = 0.5  # left knee
        
        # ========== 3. 踝关节对称并放平 ==========
        current_qpos[13] = current_qpos[7]  # ankle_y_left = ankle_y_right
        current_qpos[14] = current_qpos[8]  # ankle_x_left = ankle_x_right
        # 踝关节放平
        current_qpos[7] = 0.0   # right ankle_y
        current_qpos[8] = 0.0   # right ankle_x
        current_qpos[13] = 0.0  # left ankle_y
        current_qpos[14] = 0.0  # left ankle_x
        
        # ========== 4. 关键：调整髋关节让双脚着地 ==========
        # 先应用当前角度
        self.data.qpos[7:7+self.nu] = current_qpos
        mujoco.mj_forward(self.model, self.data)
        
        # 获取脚的高度
        left_foot = self.data.geom_xpos[self.model.geom('foot1_left').id]
        right_foot = self.data.geom_xpos[self.model.geom('foot1_right').id]
        print(f"初始: 左脚 Z={left_foot[2]:.3f}, 右脚 Z={right_foot[2]:.3f}")
        
        # 通过调整 hip_z（大腿前后摆动）来调整脚的前后位置
        # 通过调整躯干高度来让双脚落地
        target_foot_z = 0.0  # 期望脚的高度
        
        # 调整躯干高度（降低骨盆）
        self.data.qpos[2] = 0.8  # 降低躯干
        
        # 微调髋关节的 hip_z 让脚放平
        # 如果脚陷地，减小 hip_z 的负值；如果脚悬空，增大 hip_z 的负值
        current_qpos[4] = -0.3   # right hip_z（负值=大腿向后）
        current_qpos[10] = -0.3  # left hip_z
        
        # 应用最终调整
        self.data.qpos[7:7+self.nu] = current_qpos
        self.target_qpos = current_qpos.copy()
        
        # 再次验证
        mujoco.mj_forward(self.model, self.data)
        left_foot = self.data.geom_xpos[self.model.geom('foot1_left').id]
        right_foot = self.data.geom_xpos[self.model.geom('foot1_right').id]
        print(f"调整后: 左脚 Z={left_foot[2]:.3f}, 右脚 Z={right_foot[2]:.3f}")
        print(f"躯干高度: {self.data.qpos[2]:.3f}")
        
        # 如果脚还是离地，继续降低躯干
        if left_foot[2] > 0.05 or right_foot[2] > 0.05:
            self.data.qpos[2] -= 0.1
            print(f"降低躯干至: {self.data.qpos[2]:.3f}")
            self.target_qpos[2] = self.data.qpos[2]
            mujoco.mj_forward(self.model, self.data)
    
    def set_standing_pose3(self):
        """设置双腿站姿，确保双脚对齐在地面上"""
        
        # 加载 keyframe 1 作为基础
        mujoco.mj_resetDataKeyframe(self.model, self.data, 1)
        
        # 获取当前状态
        current_qpos = self.data.qpos[7:7+self.nu].copy()
        
        # ========== 1. 髋关节对称 ==========
        current_qpos[9] = current_qpos[3]   # left hip_x = right hip_x
        current_qpos[10] = current_qpos[4]  # left hip_z = right hip_z  
        current_qpos[11] = -current_qpos[5] # left hip_y = -right hip_y
        
        # ========== 2. 膝关节对称 ==========
        current_qpos[12] = current_qpos[6]  # left knee = right knee
        
        # ========== 3. 踝关节对称 ==========
        current_qpos[13] = current_qpos[7]  # left ankle_y = right ankle_y
        current_qpos[14] = current_qpos[8]  # left ankle_x = right ankle_x
        
        # ========== 关键：修正双脚前后的位置（消除跨步） ==========
        # 左右髋的 hip_z 控制大腿的前后摆动，这是导致跨步的原因
        # 让左右脚的 Z 坐标对齐
        
        # 先临时应用修改，计算脚的位置
        self.data.qpos[7:7+self.nu] = current_qpos
        mujoco.mj_forward(self.model, self.data)  # 更新物理计算
        
        # 获取当前双脚的位置
        left_foot = self.data.geom_xpos[self.model.geom('foot1_left').id]
        right_foot = self.data.geom_xpos[self.model.geom('foot1_right').id]
        print(f"调整前: 左脚 Z={left_foot[2]:.3f}, 右脚 Z={right_foot[2]:.3f}")
        
        # 修正髋关节的 hip_z 使双脚前后对齐
        # 假设目标是让双脚 Z 坐标相同
        foot_z_diff = left_foot[2] - right_foot[2]
        # 通过调整左右髋的 hip_z 来修正，单位：每0.1弧度约影响0.05米
        correction = foot_z_diff * 2.0  
        
        current_qpos[4] -= correction   # right hip_z
        current_qpos[10] += correction  # left hip_z
        
        # 膝关节微屈以降低重心，增加稳定性
        current_qpos[6] = 0.4   # right knee
        current_qpos[12] = 0.4  # left knee
        
        # 踝关节放平
        current_qpos[7] = 0.05  # right ankle_y
        current_qpos[8] = 0.05  # right ankle_x
        current_qpos[13] = 0.05 # left ankle_y
        current_qpos[14] = 0.05 # left ankle_x
        
        # 躯干高度稍微降低，更稳定
        self.data.qpos[2] = 0.9  # 降低骨盆高度
        
        # 应用最终修改
        self.data.qpos[7:7+self.nu] = current_qpos
        self.target_qpos = current_qpos.copy()
        
        # 再次计算验证
        mujoco.mj_forward(self.model, self.data)
        left_foot = self.data.geom_xpos[self.model.geom('foot1_left').id]
        right_foot = self.data.geom_xpos[self.model.geom('foot1_right').id]
        print(f"调整后: 左脚 Z={left_foot[2]:.3f}, 右脚 Z={right_foot[2]:.3f}")
        
        com = self.data.subtree_com[1]
        print(f"质心: x={com[0]:.3f}, z={com[2]:.3f}")
        
        print("双腿站姿设置完成（双脚已对齐）")
    
    def set_standing_pose_2(self):
        """设置双腿站姿目标，同时设置机器人的实际状态"""
        
        # 加载 keyframe 1（左腿站姿）作为基础
        mujoco.mj_resetDataKeyframe(self.model, self.data, 1)
        
        # 获取当前状态并准备修改
        current_qpos = self.data.qpos[7:7+self.nu].copy()
        
        # ========== 双腿对称调整 ==========
        # 右腿索引 3-8，左腿索引 9-14
        
        # 1. 髋关节对称
        current_qpos[9] = current_qpos[3]   # left hip_x = right hip_x
        current_qpos[10] = current_qpos[4]  # left hip_z = right hip_z
        current_qpos[11] = -current_qpos[5] # left hip_y = -right hip_y
        
        # 2. 膝关节对称
        current_qpos[12] = current_qpos[6]  # left knee = right knee
        
        # 3. 踝关节对称
        current_qpos[13] = current_qpos[7]  # left ankle_y = right ankle_y
        current_qpos[14] = current_qpos[8]  # left ankle_x = right ankle_x
        
        # 4. 膝关节微屈（可选）
        current_qpos[6] = 0.3   # right knee
        current_qpos[12] = 0.3  # left knee
        
        # 5. 踝关节放平
        current_qpos[7] = 0.05  # right ankle_y
        current_qpos[8] = 0.05  # right ankle_x
        current_qpos[13] = 0.05 # left ankle_y
        current_qpos[14] = 0.05 # left ankle_x
        
        # 同时更新实际状态和目标状态
        self.data.qpos[7:7+self.nu] = current_qpos
        self.target_qpos = current_qpos.copy()
        
        print("已设置双腿站姿")
        print(f"  左髋: {self.target_qpos[9]:.3f}, {self.target_qpos[10]:.3f}, {self.target_qpos[11]:.3f}")
        print(f"  右髋: {self.target_qpos[3]:.3f}, {self.target_qpos[4]:.3f}, {self.target_qpos[5]:.3f}")
    
    def pd_control(self):
        """执行 PD 控制"""
        current_qpos = self.data.qpos[7:7+self.nu]
        current_qvel = self.data.qvel[6:6+self.nu]
        error = self.target_qpos - current_qpos
        torque = self.kp * error - self.kd * current_qvel
        #self.data.ctrl[:] = np.clip(torque, -100, 100)
        
            # 根据不同关节设置不同力矩上限
        max_torque = np.full(self.nu, 100.0)
        for i, name in enumerate(self.actuator_names):
            if 'hip' in name:
                max_torque[i] = 300.0
            elif 'ankle' in name:
                max_torque[i] = 200.0
            elif 'knee' in name:
                max_torque[i] = 200.0
                
        self.data.ctrl[:] = np.clip(torque, -max_torque, max_torque)
        
    def run_diag(self, duration=15.0):
        self.set_standing_pose()
        
        # 诊断初始状态
        print("\n=== 初始重心分析 ===")
        com = self.data.subtree_com[1]
        left_foot = self.data.geom_xpos[self.model.geom('foot1_left').id]
        right_foot = self.data.geom_xpos[self.model.geom('foot1_right').id]
        print(f"质心位置: x={com[0]:.3f}, z={com[2]:.3f}")
        print(f"左脚位置: x={left_foot[0]:.3f}, z={left_foot[2]:.3f}")
        print(f"右脚位置: x={right_foot[0]:.3f}, z={right_foot[2]:.3f}")
        
        foot_center_x = (left_foot[0] + right_foot[0]) / 2
        print(f"双脚中心 X: {foot_center_x:.3f}")
        print(f"重心偏移: {com[0] - foot_center_x:.3f}m")
        
        if abs(com[0] - foot_center_x) > 0.05:
            print("⚠️ 警告：初始重心偏移超过 5cm，必然摔倒！")
        
        input("按 Enter 开始仿真...")  # 暂停，让你有时间查看
    
    def run(self, duration=15.0):
        """运行仿真"""
        
        # 设置机器人到双腿站姿
        self.set_standing_pose()
        #self.set_crouch_pose()
        #self.set_symmetric_stand()
        
        print(f"\n开始仿真，时长: {duration} 秒")
        print("-" * 50)
        
        # 打印初始状态
        print("\n=== 初始状态 ===")
        print(f"躯干高度 (qpos[2]): {self.data.qpos[2]:.3f}")
        left_foot = self.data.geom_xpos[self.model.geom('foot1_left').id][2]
        right_foot = self.data.geom_xpos[self.model.geom('foot1_right').id][2]
        print(f"左脚高度: {left_foot:.3f}, 右脚高度: {right_foot:.3f}")
        print(f"左右脚高度差: {abs(left_foot - right_foot):.3f}")
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            step = 0
            last_print_time = 0
            
            while viewer.is_running() and self.data.time < duration:
                # 执行 PD 控制
                self.pd_control()
                
                # 步进仿真
                mujoco.mj_step(self.model, self.data)
                viewer.sync()
                time.sleep(self.model.opt.timestep)
                """
                # 每 0.5 秒打印一次诊断信息
                if self.data.time - last_print_time >= 0.5:
                    last_print_time = self.data.time
                    
                    # 关键数据
                    com_x = self.data.subtree_com[1][0]  # 躯干质心 x 位置
                    com_z = self.data.subtree_com[1][2]  # 躯干质心 z 高度
                    left_foot_z = self.data.geom_xpos[self.model.geom('foot1_left').id][2]
                    right_foot_z = self.data.geom_xpos[self.model.geom('foot1_right').id][2]
                    
                    # 髋关节角度误差
                    hip_error = 0
                    for i, name in enumerate(self.actuator_names):
                        if 'hip' in name:
                            error = abs(self.target_qpos[i] - self.data.qpos[7+i])
                            hip_error += error
                    
                    print(f"\n时间: {self.data.time:.2f}s")
                    print(f"  躯干高度: {self.data.qpos[2]:.3f}m | 质心 Z: {com_z:.3f}m")
                    print(f"  质心 X 偏移: {com_x:.3f}m")
                    print(f"  左脚高: {left_foot_z:.3f}m | 右脚高: {right_foot_z:.3f}m")
                    print(f"  髋关节总误差: {hip_error:.4f} rad")
                    
                    # 检查是否即将摔倒
                    if com_x > 0.1 or com_x < -0.1:
                        print(f"  ⚠️ 警告：质心 X 偏移过大，即将向{'右' if com_x > 0 else '左'}侧摔倒")
                    if left_foot_z > 0.05 or right_foot_z > 0.05:
                        print(f"  ⚠️ 警告：脚离地，支撑不稳定")
                """
                
                # 在仿真循环中
                if step % 100 == 0:
                    left_foot = self.data.geom_xpos[self.model.geom('foot1_left').id][2]
                    right_foot = self.data.geom_xpos[self.model.geom('foot1_right').id][2]
                    print(f"时间: {self.data.time:.2f}s | 左脚: {left_foot:.3f} | 右脚: {right_foot:.3f} | 躯干: {self.data.qpos[2]:.3f}")
                
                step += 1
        
        print("-" * 50)
        print(f"仿真完成")
    
    
    def run_backup(self, duration=15.0):
        """运行仿真"""
        
        # 设置机器人到双腿站姿（实际状态和目标状态一致）
        self.set_standing_pose()
        
        print(f"\n开始仿真，时长: {duration} 秒")
        print("-" * 50)
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            start_time = time.time()
            step = 0
            
            while viewer.is_running() and self.data.time < duration:
                # 执行 PD 控制
                self.pd_control()
                
                # 步进仿真
                mujoco.mj_step(self.model, self.data)
                
                # 同步视图
                viewer.sync()
                
                # 控制实时速度
                time.sleep(self.model.opt.timestep)
                
                # 打印状态
                if step % 500 == 0:
                    height = self.data.qpos[2]
                    print(f"时间: {self.data.time:.2f}s | 躯干高度: {height:.2f}m")
                
                step += 1
        
        print("-" * 50)
        print(f"仿真完成")


# ==================== 主函数 ====================
def main():
    try:
        controller = HumanoidController()
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)
    
    controller.run(duration=15.0)


if __name__ == "__main__":
    main()