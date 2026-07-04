import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path("/home/zhaopengfei/miniconda3/pkgs/libmujoco-3.9.0-h70afa4a_0/share/mujoco/model/sleep/humanoid.xml")
data = mujoco.MjData(model)

# 重置到 Keyframe 0
mujoco.mj_resetDataKeyframe(model, data, 0)

# 1. 检查质心 (CoM) 位置
print("=" * 30)
com = data.subtree_com[1]  # 索引1通常是躯干 (torso)
print(f"躯干质心位置 (x, z): ({com[0]:.3f}, {com[2]:.3f})")

# 2. 检查左右脚底位置
left_foot = data.geom_xpos[model.geom('foot_left').id]
right_foot = data.geom_xpos[model.geom('foot_right').id]
print(f"左脚位置 (x, z): ({left_foot[0]:.3f}, {left_foot[2]:.3f})")
print(f"右脚位置 (x, z): ({right_foot[0]:.3f}, {right_foot[2]:.3f})")

# 3. 检查脚底是否完全着地（检查脚跟和脚掌的高度）
# 这需要你的模型有相应的 geom，这里只是一个示例思路
foot_geom_names = ['foot_left', 'foot_right'] # 需替换为模型中的实际名称
for name in foot_geom_names:
    pos = data.geom_xpos[model.geom(name).id]
    print(f"{name} Z 轴高度: {pos[2]:.3f}")

# 4. 简单诊断
print("\n诊断建议：")
print(f"- 质心在 X 轴偏离零点 {com[0]:.3f}m，可能需要调整。")
if abs(left_foot[2] - right_foot[2]) > 0.005:
    print("- 左右脚底板高度不一致，初始姿态不平。")