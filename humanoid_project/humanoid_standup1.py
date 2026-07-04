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
    
    # 候选路径列表
    candidates = []
    
    # 1. 从 conda 环境查找
    conda_prefix = os.environ.get('CONDA_PREFIX', '')
    if conda_prefix:
        candidates.extend([
            os.path.join(conda_prefix, 'share', 'mujoco', 'model', 'humanoid.xml'),
            os.path.join(conda_prefix, 'lib', 'python3.10', 'site-packages', 'mujoco', 'model', 'humanoid.xml'),
            os.path.join(conda_prefix, 'lib', 'python3.9', 'site-packages', 'mujoco', 'model', 'humanoid.xml'),
        ])
    
    # 2. 从用户目录查找
    home = os.path.expanduser('~')
    candidates.extend([
        os.path.join(home, '.mujoco', 'mujoco210', 'model', 'humanoid.xml'),
        os.path.join(home, '.mujoco', 'mujoco200', 'model', 'humanoid.xml'),
        os.path.join(home, 'miniconda3', 'envs', 'humanoid', 'share', 'mujoco', 'model', 'humanoid.xml'),
        os.path.join(home, 'miniconda3', 'envs', 'humanoid', 'lib', 'python3.10', 'site-packages', 'mujoco', 'model', 'humanoid.xml'),
    ])
    
    # 3. 系统目录
    candidates.extend([
        '/usr/share/mujoco/model/humanoid.xml',
        '/usr/local/share/mujoco/model/humanoid.xml',
    ])
    
    # 检查每个候选路径
    for path in candidates:
        if os.path.exists(path):
            return path
    
    # 4. 最后手段：用 find 命令搜索
    print("未找到 humanoid.xml，正在搜索...")
    import subprocess
    try:
        result = subprocess.run(
            ['find', home, '-name', 'humanoid.xml', '-path', '*mujoco*', '-type', 'f'],
            capture_output=True, text=True, timeout=30
        )
        paths = result.stdout.strip().split('\n')
        for path in paths:
            if path and os.path.exists(path):
                print(f"找到模型: {path}")
                return path
    except Exception as e:
        print(f"搜索出错: {e}")
    
    return None


# ==================== PD 控制器 ====================
class HumanoidController:
    def __init__(self, model_path=None):
        """初始化控制器"""
        
        # 查找模型
        if model_path is None:
            model_path = find_humanoid_model()
        
        if model_path is None:
            raise FileNotFoundError(
                "找不到 humanoid.xml 模型文件！\n"
                "请确认已安装: conda install -c conda-forge mujoco"
            )
        
        print(f"加载模型: {model_path}")
        #pathtest = "/home/zhaopengfei/miniconda3/envs/humanoid/share/mujoco/model/tendon_arm/arm26.xml"
        #pathtest = "/home/zhaopengfei/miniconda3/envs/humanoid/share/mujoco/model/humanoid/humanoid100.xml"
        self.model = mujoco.MjModel.from_xml_path(model_path) 
        self.data = mujoco.MjData(self.model)
        
        """
        # 获取所有关节的名称
        print("索引映射表 (从 qpos 索引7开始):")
        for i in range(self.model.njnt): # njnt 是关节 (joint) 的数量
            # mj_id2name 通过关节索引获取其名称
            joint_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            if joint_name:
                # 注意：关节对应的 qpos 索引需要根据关节类型计算，此处简化了
                # 更精确的映射可以使用 model.jnt_qposadr[i]
                qpos_idx = self.model.jnt_qposadr[i] 
                print(f"  qpos 索引 {qpos_idx}  -> 关节: {joint_name}")
        
        
        torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        # 修正质心位置：将 x 方向偏移从 0.016 改为 0.0
        self.model.body_pos[torso_id, 0] = 0.0
        print(f"已修正质心位置: x偏移从 0.016 改为 {self.model.body_pos[torso_id, 0]}")
        
        # 修正质心后，再获取脚部位置
        left_foot = self.data.geom_xpos[self.model.geom('foot1_left').id]
        right_foot = self.data.geom_xpos[self.model.geom('foot1_right').id]
        print(f"左脚位置 (x, z): ({left_foot[0]:.3f}, {left_foot[2]:.3f})")
        print(f"右脚位置 (x, z): ({right_foot[0]:.3f}, {right_foot[2]:.3f})")
        
        """
        # PD 控制器参数（可调节）
        # self.kp = 150      # 比例增益
        # self.kd = 10       # 微分增益
        
        # 获取执行器（actuator）的数量，也就是你能够控制的关节数量
        self.nu = self.model.nu
        print(f"可控制的关节/执行器数量: {self.nu}")
        
        # 为每个关节初始化独立的 kp 和 kd 数组
        # 这里先给一个你之前调试得出的、比较有效的起始值
        base_kp = 100.0
        base_kd = 10.0
        self.kp = np.full(self.nu, base_kp)
        self.kd = np.full(self.nu, base_kd)
        
        # --- 重点：根据关节名称，为关键关节单独设置更高的增益 ---
        # 你需要打印或查看 XML 文件，确认关节名称。这里为你提供参考名称列表。
        # 下肢关键关节（需要高强度支撑）：
        hip_joints = ['right_hip_x', 'right_hip_z', 'right_hip_y', 
                    'left_hip_x', 'left_hip_z', 'left_hip_y']
        knee_joints = ['right_knee', 'left_knee']
        shoulder_joints = ['shoulder1_right', 'shoulder2_right', 
                        'shoulder1_left', 'shoulder2_left']
        ankle_joints = ['ankle_y_right', 'ankle_x_right', 
                        'ankle_y_left', 'ankle_x_left']
        abdomen_joints = ['abdomen_z', 'abdomen_y', 'abdomen_x']
        
        for i in range(self.nu):
            # 获取执行器对应的关节名称
            actuator_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)

            print(f"{i}: {actuator_name}")
            
            """
            if actuator_name in hip_joints:
                self.kp[i] = 200.0  # 髋关节需要更大的力
                self.kd[i] = 20.0
            elif actuator_name in knee_joints:
                self.kp[i] = 150.0
                self.kd[i] = 15.0
            elif actuator_name in shoulder_joints:
                self.kp[i] = 100.0
                self.kd[i] = 10.0
            elif actuator_name in ankle_joints:
                self.kp[i] = 150.0
                self.kd[i] = 15.0
            elif actuator_name in abdomen_joints:
                self.kp[i] = 1000.0
                self.kd[i] = 10.0
                
            if 'ankle_y' in actuator_name:
                self.kp[i] = 500.0   # 可以大胆提高，甚至尝试 400-500
                self.kd[i] = 30.0
                #print(f"强化踝关节: {actuator_name}, kp={self.kp[i]}, kd={self.kd[i]}")
            
            # 踝关节的内外翻 (ankle_x) 可以保持中等强度
            elif 'ankle_x' in actuator_name:
                self.kp[i] = 150.0
                self.kd[i] = 15.0
            """
        
        
        # 目标姿势（初始为当前姿势，后面可以修改）
        self.target_qpos = self.data.qpos[7:7+self.nu].copy()
        
        # 统计信息
        self.step_count = 0
        
        print(f"模型信息:")
        print(f"  - 关节数: {self.model.njnt}")
        print(f"  - 控制输入数: {self.model.nu}")
        print(f"  - 自由度: {self.model.nv}")

    
    def set_standing_pose_backup(self):
        """设置站姿目标（基于模型的关键帧）"""
        # 检查是否有 keyframe
        if self.model.nkey > 0:
            # 使用第一个 keyframe 作为目标
            mujoco.mj_resetDataKeyframe(self.model, self.data, 1)
            self.target_qpos = self.data.qpos[7:7+self.nu].copy()
            print("使用模型内置 keyframe 作为站姿目标")
        else:
            # 没有 keyframe，保持当前姿势微调
            print("无内置 keyframe，使用当前姿势")
            self.target_qpos = self.data.qpos[7:7+self.nu].copy()
            
        #self.target_qpos[0] = 0.0
            
        # 获取 keyframe 名称
        for i in range(self.model.nkey):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_KEY, i)
            print(f"Keyframe {i}: {name}" )
            
            
        # ========== 双腿对称调整 ==========
        # 右腿(索引3-8) 与 左腿(索引9-14) 对称
        
        # 1. 髋关节对称
        # 右侧髋关节 (3: hip_x_right, 4: hip_z_right, 5: hip_y_right)
        # 左侧髋关节 (9: hip_x_left, 10: hip_z_left, 11: hip_y_left)
        
        # hip_x (侧摆): 左右对称，值相同（因为都向外摆）
        self.target_qpos[9] = self.target_qpos[3]   # left = right
        # hip_z (俯仰): 左右对称，值相同
        self.target_qpos[10] = self.target_qpos[4]  # left = right
        # hip_y (旋转): 左右对称，值相反（内旋/外旋方向相反）
        self.target_qpos[11] = -self.target_qpos[5] # left = -right
        
        # 2. 膝关节对称：左右角度相同
        self.target_qpos[12] = self.target_qpos[6]  # knee_left = knee_right
        # 可选：让膝关节微屈（0.3弧度≈17度）
        # self.target_qpos[6] = 0.3
        # self.target_qpos[12] = 0.3
        
        # 3. 踝关节对称
        self.target_qpos[13] = self.target_qpos[7]  # ankle_y_left = ankle_y_right
        self.target_qpos[14] = self.target_qpos[8]  # ankle_x_left = ankle_x_right
        # 可选：让脚掌放平（踝关节角度接近0）
        # self.target_qpos[7] = 0.05
        # self.target_qpos[8] = 0.05
        # self.target_qpos[13] = 0.05
        # self.target_qpos[14] = 0.05
        
        # 4. 腹部/躯干保持中立（索引0-2）
        # 不需要特别调整，保持当前值
        if self.data.time == 0:
            print("目标站姿构造完成：")
            print(f"  左髋角度: {self.target_qpos[9]:.3f}, {self.target_qpos[10]:.3f}, {self.target_qpos[11]:.3f}")
            print(f"  右髋角度: {self.target_qpos[3]:.3f}, {self.target_qpos[4]:.3f}, {self.target_qpos[5]:.3f}")    
    
    def set_standing_pose(self):
        
        """
        设置站姿目标，同时修改机器人的实际状态
        """
        
        if self.model.nkey > 0:
            # 先加载 keyframe 作为基础
            mujoco.mj_resetDataKeyframe(self.model, self.data, 1)
            
            # 获取当前状态并准备修改
            current_qpos = self.data.qpos[7:7+self.nu].copy()
            
            # ========== 双腿对称调整（同时修改目标值和当前值） ==========
            
            # 1. 髋关节对称
            current_qpos[9] = current_qpos[3]   # left hip_x = right hip_x
            current_qpos[10] = current_qpos[4]  # left hip_z = right hip_z
            current_qpos[11] = -current_qpos[5] # left hip_y = -right hip_y
            
            # 2. 膝关节对称
            current_qpos[12] = current_qpos[6]  # left knee = right knee
            
            # 3. 踝关节对称
            current_qpos[13] = current_qpos[7]  # left ankle_y = right ankle_y
            current_qpos[14] = current_qpos[8]  # left ankle_x = right ankle_x
            
            # 4. 腹部保持中立（可选）
            # current_qpos[0] = 0.0  # abdomen_z
            # current_qpos[1] = 0.0  # abdomen_y  
            # current_qpos[2] = 0.0  # abdomen_x
            
            # 关键：同时更新机器人的实际状态和控制器的目标
            self.data.qpos[7:7+self.nu] = current_qpos
            self.target_qpos = current_qpos.copy()
            
            print("已设置双腿站姿（同时更新了机器人的实际状态和目标）")
            print(f"  左髋: {self.target_qpos[9]:.3f}, {self.target_qpos[10]:.3f}, {self.target_qpos[11]:.3f}")
            print(f"  右髋: {self.target_qpos[3]:.3f}, {self.target_qpos[4]:.3f}, {self.target_qpos[5]:.3f}")
        else:
            print("无内置 keyframe，使用当前姿势")
            self.target_qpos = self.data.qpos[7:7+self.nu].copy()
    
    def set_target_from_file(self, filepath):
        """从文件加载目标关节角度"""
        try:
            target = np.loadtxt(filepath)
            if len(target) == len(self.target_qpos):
                self.target_qpos = target
                print(f"从文件加载目标姿势: {filepath}")
            else:
                print(f"目标姿势维度不匹配")
        except Exception as e:
            print(f"加载目标姿势失败: {e}")
    
    def pd_control(self):
        """执行 PD 控制，计算并施加力矩"""
        
        # 当前状态
        current_qpos = self.data.qpos[7:7+self.nu]  # 关节角度（跳过前7个自由度）
        current_qvel = self.data.qvel[6:6+self.nu]  # 关节速度（跳过前6个自由度）
        
        # 计算误差
        error = self.target_qpos - current_qpos
        
        # PD 控制律
        torque = self.kp * error - self.kd * current_qvel
        
        # 力矩限制
        max_torque = 100.0
        torque = np.clip(torque, -max_torque, max_torque)
        
        # 施加控制
        self.data.ctrl[:] = torque
        
        # 简单的水平位置修正：向前倒 -> 向后仰
        kp_pos = 1300.0   # 位置控制的比例增益，需要你微调
        correction = -kp_pos * self.data.qpos[0]  # qpos[0] 是水平位移
        # 将修正量加到负责俯仰的关节上，假设索引0是腹部的俯仰关节
        self.data.ctrl[0] += correction
    
    def step(self):
        """执行一步仿真"""
        self.pd_control()
        mujoco.mj_step(self.model, self.data)
        self.step_count += 1
    
    def get_body_height(self, body_name="torso"):
        """获取指定身体的高度（躯干高度）"""
        try:
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            return self.data.xpos[body_id][2]
        except:
            # 如果没有 torso，返回骨盆高度
            return self.data.qpos[2]
    
    def print_status(self):
        """打印当前状态"""
        height = self.get_body_height()
        print(f"时间: {self.data.time:.2f}s | 躯干高度: {height:.2f}m | 步数: {self.step_count}")
    
    def run_backup(self, duration=10.0, real_time=True):
        """运行仿真
        
        Args:
            duration: 仿真持续时间（秒）
            real_time: 是否使用实时速度（True=正常速度，False=尽可能快）
        """
        print(f"\n开始仿真，时长: {duration} 秒")
        print("-" * 50)
        
        # 重置状态
        mujoco.mj_resetData(self.model, self.data)
        
        # 设置站姿目标
        self.set_standing_pose()
        
        # 计算总步数
        total_steps = int(duration / self.model.opt.timestep)
        
        try:
            # 启动查看器（不设置 DISPLAY，让系统自动处理）
            with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
                print("仿真窗口已打开，正在运行...")
                
                for step in range(total_steps):
                    # 执行控制
                    self.pd_control()
                    
                    # 步进仿真
                    mujoco.mj_step(self.model, self.data)
                    
                    # 更新查看器
                    viewer.sync()
                    
                    # 控制实时速度
                    if real_time:
                        time.sleep(self.model.opt.timestep)
                    
                    #for index in range(7):
                    #    print(f"indexvalue: {index} | {self.data.qpos[index]:2f}")
                    
                    if step % 100 == 0:
                        print(f"stepqpos0: {step} | {self.data.qpos[0]:2f}")
                        print(f"targetqpos0: {step} | {self.target_qpos[0]:2f}")
                    
                    # 定期打印状态
                    if step % 1000 == 0:
                        height = self.get_body_height()
                        print(f"时间: {self.data.time:.2f}s | 躯干高度: {height:.2f}m")
                    
                    # 检查是否退出（按 ESC）
                    if not viewer.is_running():
                        print("用户中断仿真")
                        break
                        
        except Exception as e:
            print(f"仿真出错: {e}")
            print("\n如果看到 OpenGL 相关错误，请尝试:")
            print("  1. 确认 VcXsrv 已启动并勾选了 'Disable access control'")
            print("  2. 运行 'export DISPLAY=localhost:0' 后再执行脚本")
            raise
        
        print("-" * 50)
        print(f"仿真完成，总步数: {self.step_count}")

    def run(self, duration=15.0, real_time=True):
        # 重置到初始状态
        mujoco.mj_resetData(self.model, self.data)
        
        # 保存初始姿态
        start_qpos = self.data.qpos[7:7+self.nu].copy()
        # 构造最终站姿目标
        self.set_standing_pose()

        final_qpos = self.target_qpos.copy()
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            start_time = time.time()
            while viewer.is_running() and self.data.time < duration:
                # 软启动：前3秒内从初始姿态插值到最终站姿
                t = min(1.0, self.data.time / 3.0)
                self.target_qpos = (1-t) * start_qpos + t * final_qpos
                
                # PD控制
                error = self.target_qpos - self.data.qpos[7:7+self.nu]
                torque = self.kp * error - self.kd * self.data.qvel[6:6+self.nu]
                self.data.ctrl[:] = np.clip(torque, -150, 150)
                
                mujoco.mj_step(self.model, self.data)
                viewer.sync()
                time.sleep(self.model.opt.timestep)

# ==================== 主函数 ====================
def main():
    """主函数"""
    
    # 可选：如果你想手动设置 DISPLAY，取消下面的注释
    # 但注意：根据你的测试结果，不设置反而能工作
    # os.environ['DISPLAY'] = 'localhost:0'
    
    # 创建控制器
    try:
        controller = HumanoidController()
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)
    
    # 可选：调整 PD 参数
    # controller.kp = 1
    # controller.kd = 2
    
    # 运行仿真
    controller.run(duration=15.0, real_time=True)


if __name__ == "__main__":
    main()