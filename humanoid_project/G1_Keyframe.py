#!/usr/bin/env python3
"""
G1 模型可视化 - 无控制，仅加载 keyframe
"""

import mujoco
import mujoco.viewer
import os
import sys

def find_g1_model():
    """查找 G1 模型文件"""
    home = os.path.expanduser('~')
    
    candidates = [
        os.path.join(home, 'mujoco_menagerie/unitree_g1/scene.xml'),
        os.path.join(home, 'mujoco_menagerie/unitree_g1/g1.xml'),
        os.path.join(home, 'mujoco_menagerie/unitree_g1/g1_29dof.xml'),
    ]
    
    for path in candidates:
        if os.path.exists(path):
            print(f"找到模型: {path}")
            return path
    
    print("错误: 未找到 G1 模型")
    return None

def main():
    model_path = find_g1_model()
    if model_path is None:
        sys.exit(1)
    
    # 加载模型
    print(f"加载模型: {model_path}")
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    # 打印 keyframe 信息
    print(f"\n模型共有 {model.nkey} 个 keyframe:")
    for kf in range(model.nkey):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, kf)
        print(f"  Keyframe {kf}: {name}")
    
    # 如果有 keyframe，加载第一个
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
        print(f"\n已加载 Keyframe 0")
        
        # 打印初始状态
        print(f"躯干高度 (qpos[2]): {data.qpos[2]:.3f}m")
        print(f"左膝关节角度: {data.qpos[7+10]:.3f} rad")
        print(f"右膝关节角度: {data.qpos[7+16]:.3f} rad")
    else:
        print("模型无 keyframe，使用默认初始姿态")
        mujoco.mj_resetData(model, data)
    
    print("\n启动可视化窗口...")
    print("按 ESC 退出")
    
    # 启动查看器（无控制，只观察）
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            # 不施加任何控制，只步进仿真
            mujoco.mj_step(model, data)
            viewer.sync()
            # 控制仿真速度
            time.sleep(model.opt.timestep)

if __name__ == "__main__":
    import time
    main()