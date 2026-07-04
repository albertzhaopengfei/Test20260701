import mujoco
import numpy as np

# 加载你的模型
model = mujoco.MjModel.from_xml_path("/home/zhaopengfei/miniconda3/pkgs/libmujoco-3.9.0-h70afa4a_0/share/mujoco/model/sleep/humanoid.xml")

# 打印模型中的身体 (body) 数量
print(f"模型中共有 {model.nbody} 个身体部位。")

# 遍历并打印每个身体部位的质量和惯性参数
# 注意：身体索引 0 通常是世界 (world)，从 1 开始是机器人部件
for i in range(1, model.nbody):
    body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
    # 质量 (mass)
    mass = model.body_mass[i]
    # 惯性矩阵对角线元素 (inertia)
    inertia = model.body_inertia[i]
    
    print(f"身体 '{body_name}':")
    print(f"  质量 (mass) = {mass:.4f} kg")
    print(f"  惯性 (inertia) = [{inertia[0]:.4f}, {inertia[1]:.4f}, {inertia[2]:.4f}]")