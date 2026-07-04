#!/usr/bin/env python3
"""
人形机器人站立控制 - 手动渲染版本
"""

import mujoco
import mujoco.viewer
import numpy as np
import time
import os
import sys
import glfw

def find_humanoid_model():
    """查找模型（同上）"""
    home = os.path.expanduser('~')
    candidates = [
        os.path.join(home, 'miniconda3', 'envs', 'humanoid', 'share', 'mujoco', 'model', 'humanoid.xml'),
        os.path.join(home, 'miniconda3', 'envs', 'humanoid', 'lib', 'python3.10', 'site-packages', 'mujoco', 'model', 'humanoid.xml'),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    
    import subprocess
    result = subprocess.run(['find', home, '-name', 'humanoid.xml', '-path', '*mujoco*'],
                           capture_output=True, text=True)
    paths = result.stdout.strip().split('\n')
    for path in paths:
        if path and os.path.exists(path):
            return path
    return None

def main():
    # 查找模型
    model_path = find_humanoid_model()
    if not model_path:
        print("找不到模型文件")
        sys.exit(1)
    
    print(f"加载模型: {model_path}")
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    # PD 参数
    kp, kd = 150, 10
    
    # 设置目标姿势
    mujoco.mj_resetData(model, data)
    target_qpos = data.qpos[7:].copy()
    
    # 启动查看器
    print("启动仿真窗口...")
    viewer = mujoco.viewer.launch_passive(model, data)
    
    if viewer is None or not viewer.is_running():
        print("无法启动查看器，尝试无头模式")
        # 无头模式运行
        for i in range(10000):
            error = target_qpos - data.qpos[7:]
            torque = kp * error - kd * data.qvel[6:]
            data.ctrl[:] = np.clip(torque, -100, 100)
            mujoco.mj_step(model, data)
            if i % 1000 == 0:
                print(f"时间: {data.time:.2f}s, 高度: {data.qpos[2]:.2f}m")
        return
    
    print("仿真运行中...")
    
    try:
        while viewer.is_running():
            # PD 控制
            error = target_qpos - data.qpos[7:]
            torque = kp * error - kd * data.qvel[6:]
            data.ctrl[:] = np.clip(torque, -100, 100)
            
            # 步进
            mujoco.mj_step(model, data)
            
            # 同步视图
            viewer.sync()
            
            # 控制速度
            time.sleep(model.opt.timestep)
            
            # 打印状态
            if int(data.time * 10) % 50 == 0:
                print(f"时间: {data.time:.2f}s, 高度: {data.qpos[2]:.2f}m")
                
    except KeyboardInterrupt:
        print("用户中断")
    finally:
        viewer.close()
        print("仿真结束")

if __name__ == "__main__":
    main()