import mujoco
import mujoco.viewer
import os
import sys
import time

# ==================== 查找模型文件 ====================
def find_g1_model():
    home = os.path.expanduser('~')
    candidates = [
        os.path.join(home, 'mujoco_menagerie/unitree_g1/scene.xml'),
        os.path.join(home, 'mujoco_menagerie/unitree_g1/g1.xml'),
        os.path.join(home, 'mujoco_menagerie/unitree_g1/g1_29dof.xml'),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None

# ==================== 主函数 ====================
def main():
    model_path = find_g1_model()
    if model_path is None:
        print("未找到 G1 模型文件")
        sys.exit(1)

    print(f"加载模型: {model_path}")
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)

    # 重置到第一个关键帧（已知是稳定的站姿）
    mujoco.mj_resetDataKeyframe(model, data, 0)
    print("已加载 Keyframe 0")

    # 获取关节数量
    nu = model.nu
    print(f"可控制关节数量: {nu}")

    print("\n=== 当前站立姿态状态 ===")
    print(f"躯干高度 (qpos[2]): {data.qpos[2]:.3f}m")
    print(f"左膝关节角度 (rad/deg): {data.qpos[7+10]:.3f} / {data.qpos[7+10] / 3.14 * 180:.1f}°")
    print(f"右膝关节角度 (rad/deg): {data.qpos[7+16]:.3f} / {data.qpos[7+16] / 3.14 * 180:.1f}°")
    
    # 这是一个实验性的“空白”控制器：不施加任何外力，只观察
    print("\n启动可视化，不施加任何控制，观察机器人是否能维持站姿...")
    print("如果机器人能稳定站立超过 15 秒，说明模型和控制分离是正确的。")
    print("按 ESC 退出。")

    # 启动查看器
    with mujoco.viewer.launch_passive(model, data) as viewer:
        step = 0
        while viewer.is_running():
            # 关键：不施加任何控制
            # data.ctrl[:] = 0   # 这一行可以不加，因为默认就是0
            
            # 步进仿真
            mujoco.mj_step(model, data)
            viewer.sync()
            
            # 每100步打印一次状态
            if step % 100 == 0:
                com = data.subtree_com[1] if model.nbody > 1 else [0, 0, 0]
                print(f"时间: {data.time:.2f}s | 躯干高: {data.qpos[2]:.2f}m | 质心Z: {com[2]:.2f}m | 左膝: {data.qpos[7+10]:.3f}")
            
            step += 1
            time.sleep(model.opt.timestep)  # 保持实时速度

if __name__ == "__main__":
    main()