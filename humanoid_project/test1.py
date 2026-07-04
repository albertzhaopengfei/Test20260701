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
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        
        # PD 控制器参数（可调节）
        self.kp = 50      # 比例增益
        self.kd = 1       # 微分增益
        
        # 目标姿势（初始为当前姿势，后面可以修改）
        self.target_qpos = self.data.qpos[7:].copy()
        
        # 统计信息
        self.step_count = 0
        
        print(f"模型信息:")
        print(f"  - 关节数: {self.model.njnt}")
        print(f"  - 控制输入数: {self.model.nu}")
        print(f"  - 自由度: {self.model.nv}")
    
    def set_standing_pose(self):
        """设置站姿目标（基于模型的关键帧）"""
        # 检查是否有 keyframe
        if self.model.nkey > 0:
            # 使用第一个 keyframe 作为目标
            mujoco.mj_resetDataKeyframe(self.model, self.data, 1)
            self.target_qpos = self.data.qpos[7:].copy()
            print("使用模型内置 keyframe 作为站姿目标")
        else:
            # 没有 keyframe，保持当前姿势微调
            print("无内置 keyframe，使用当前姿势")
            self.target_qpos = self.data.qpos[7:].copy()
            
        # 获取 keyframe 名称
        for i in range(self.model.nkey):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_KEY, i)
            print(f"Keyframe {i}: {name}" )
    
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
        current_qpos = self.data.qpos[7:]  # 关节角度（跳过前7个自由度）
        current_qvel = self.data.qvel[6:]  # 关节速度（跳过前6个自由度）
        
        # 计算误差
        error = self.target_qpos - current_qpos
        
        # PD 控制律
        torque = self.kp * error - self.kd * current_qvel
        
        # 力矩限制
        max_torque = 100.0
        torque = np.clip(torque, -max_torque, max_torque)
        
        # 施加控制
        self.data.ctrl[:] = torque
    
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
    
    def run(self, duration=10.0, real_time=True):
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