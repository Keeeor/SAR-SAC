import numpy as np
import math
import time
import random
import cosysairsim as airsim  
import torch
from typing import Optional   

# =================================================================
# 1. 全局配置
# =================================================================

# [物理/环境限制]
BOUNDARY = 40.0 
MAX_LINEAR_SPEED = 3.0       
MAX_YAW_RATE = math.pi / 4  

ACCEPT_RADIUS = 3.0         
MAX_STEPS_3D = 300
NUM_SAMPLES = 5000        

# 高度限制 (NED: 地面0, 空中负数)  
SAFE_ALTITUDE_MAX = -50.0   

# [基础惩罚系数]
ARRIVE_REWARD = 20.0
COLLISION_PENALTY = 15.0      
TIMEOUT_PENALTY = 10.0
HEIGHT_PENALTY = 5.0


# [通用训练超参数]
HIDDEN_DIM = 256      
BATCH_SIZE = 256
LR = 1e-4               
GAMMA = 0.99            
TAU = 0.005
BUFFER_SIZE = 200000
UPDATE_EVERY = 1
UPDATE_AFTER = 1000     
NUM_UPDATES = 1
MOVE_DURATION = 1

# [验证参数]
VALIDATION_INTERVAL = 100   
VALIDATION_RUNS = 50    

# [维度定义]
STATE_DIM_3D = 17  
ACTION_DIM_3D = 4 

# =================================================================
# 2. 辅助函数
# =================================================================
def to_eularian_angles(q):
    w, x, y, z = q.w_val, q.x_val, q.y_val, q.z_val
    ysqr = y * y
    t0 = +2.0 * (w*x + y*z)
    t1 = +1.0 - 2.0*(x*x + ysqr)
    roll = math.atan2(t0, t1)
    t2 = +2.0 * (w*y - z*x)
    t2 = 1.0 if t2 > 1.0 else t2
    t2 = -1.0 if t2 < -1.0 else t2
    pitch = math.asin(t2)
    t3 = +2.0 * (w*z + x*y)
    t4 = +1.0 - 2.0 * (ysqr + z*z)
    yaw = math.atan2(t3, t4)
    return (pitch, roll, yaw)

def validate_agent_3d(env_instance, agent_instance, runs=VALIDATION_RUNS):
    print(f"--- [Validation] Starting {runs} runs ---")
    success_list = []
    
    for i in range(runs):
        try:
            s_raw = env_instance.reset()
            # 验证时不应该更新归一化统计量
            if hasattr(agent_instance, 'normalize'):
                s_norm = agent_instance.normalize(s_raw, update=False)
            else:
                s_norm = s_raw
            
            # 确保状态是正确的形状
            if isinstance(s_norm, (list, tuple)):
                s_norm = np.array(s_norm)
            elif not isinstance(s_norm, np.ndarray):
                s_norm = np.asarray(s_norm)
            
            done = False
            hit_done = False 
            
            for step in range(MAX_STEPS_3D):
                # 检查 agent 是否有 select_action 方法
                if hasattr(agent_instance, 'select_action'):
                    # 确保输入状态是正确的numpy数组
                    s_input = np.asarray(s_norm)
                    a = agent_instance.select_action(s_input, evaluate=True)
                else:
                    a = np.random.uniform(-1, 1, env_instance.action_dim)
                
                s2_raw, r, done, info = env_instance.step(a)
                
                # 验证过程中同样不更新归一化统计量
                if hasattr(agent_instance, 'normalize'):
                    s_norm = agent_instance.normalize(s2_raw, update=False)
                else:
                    s_norm = s2_raw
                
                # 确保下一个状态也是正确的形状
                if isinstance(s_norm, (list, tuple)):
                    s_norm = np.array(s_norm)
                elif not isinstance(s_norm, np.ndarray):
                    s_norm = np.asarray(s_norm)
                
                if done:
                    is_success = 1 if info.get("arrive", False) else 0
                    success_list.append(is_success)
                    hit_done = True
                    break
            
            if not hit_done:
                success_list.append(0) 
                
        except Exception as e:
            print(f"[Validation] Run {i} crashed: {e}. Reconnecting...")
            try: env_instance.reconnect()
            except: pass
            success_list.append(0)

    val_sr = np.mean(success_list) if success_list else 0.0
    print(f"--- [Validation] Result: {val_sr:.4f} ---")
    return val_sr

# =================================================================
# 3. AirSim 3D 基础环境类
# =================================================================
class BaseAirSim3DEnv:
    def __init__(self, ip="", port=41451):
        self.ip = ip
        self.port = port
        self.client: Optional[airsim.MultirotorClient] = None
        
        try:
            self.reconnect()
        except Exception as e:
            print(f"[Warning] Initial connection failed: {e}")
        
        self.state_dim = STATE_DIM_3D
        self.action_dim = ACTION_DIM_3D
        self.dt = MOVE_DURATION
        
        self.pos = np.zeros(3)
        self.vel = np.zeros(3)
        self.yaw = 0.0
        self.target_position = np.zeros(3)
        self.last_distance = 0.0
        self.step_count = 0
        
        self.DENSE_ZONE_NUMBER = 4
        self.active_dense_zones = []
        self.QUADRANTS = [
            {'x': [-45, -5], 'y': [5, 45]},   
            {'x': [5, 45],   'y': [5, 45]},   
            {'x': [5, 45],   'y': [-45, -5]}, 
            {'x': [-45, -5], 'y': [-45, -5]}  
        ]
        
        self.state_mean = None
        self.state_std = None

    def reconnect(self):
        print(f"[Env] Connecting to AirSim at {self.ip}:{self.port} ...")
        try:
            new_client = airsim.MultirotorClient(ip=self.ip, port=self.port)
            new_client.confirmConnection()
            new_client.enableApiControl(True)
            new_client.armDisarm(True)
            self.client = new_client
            print("[Env] Connected successfully!")
        except Exception as e:
            self.client = None
            print(f"[Env] Connection failed: {e}")
            raise e

    def reset(self):
        if self.client is None:
            self.reconnect()
        assert self.client is not None

        try:
            self.client.reset()
            self.client.enableApiControl(True)
            self.client.armDisarm(True)
            
            # [瞬移逻辑] start_z 是 float，本身没问题
            start_z = random.uniform(-2.0, -5.0)
            pose = airsim.Pose(airsim.Vector3r(0, 0, start_z), airsim.Quaternionr(0, 0, 0, 1))
            self.client.simSetVehiclePose(pose, True)
            
            # [稳定化] 确保参数是 float
            self.client.moveByVelocityAsync(0.0, 0.0, 0.0, 0.5).join()
            
        except Exception as e:
            print(f"[Error] Reset failed: {e}, retrying...")
            self.reconnect()
            assert self.client is not None
            self.client.reset()
            self.client.enableApiControl(True)
            self.client.armDisarm(True)
            
            start_z = random.uniform(-2.0, -5.0)
            pose = airsim.Pose(airsim.Vector3r(0, 0, start_z), airsim.Quaternionr(0, 0, 0, 1))
            self.client.simSetVehiclePose(pose, True)
            self.client.moveByVelocityAsync(0.0, 0.0, 0.0, 0.5).join()

        self.step_count = 0
        self._generate_dense_zones()
        self._generate_safe_target()
        self._update_state()
        self.last_distance = np.linalg.norm(self.pos - self.target_position)
        
        return self.get_state()

    def _generate_dense_zones(self):
        self.active_dense_zones = []
        for i in range(self.DENSE_ZONE_NUMBER):
            quad = self.QUADRANTS[i % 4]

            #随机位置
            # cx = random.uniform(quad['x'][0], quad['x'][1])
            # cy = random.uniform(quad['y'][0], quad['y'][1])
            # r = random.uniform(4.0, 6.0)

            #固定位置
            cx = (quad['x'][0] + quad['x'][1]) / 2
            cy = (quad['y'][0] + quad['y'][1]) / 2
            r = 5.0
            self.active_dense_zones.append({"center": np.array([cx, cy]), "radius": r})

    def _generate_safe_target(self):
        assert self.client is not None
        for _ in range(50):
            tx = random.uniform(-BOUNDARY, BOUNDARY)
            ty = random.uniform(-BOUNDARY, BOUNDARY)
            tz = random.uniform(-2, -5.0) 
            target = np.array([tx, ty, tz])
            dist = np.linalg.norm(target)
            if dist < 10.0 or dist > 50.0: 
                continue
            
            current_pose = self.client.simGetVehiclePose()
            test_pose = airsim.Pose(airsim.Vector3r(tx, ty, tz), airsim.Quaternionr(0,0,0,1))
            self.client.simSetVehiclePose(test_pose, True)
            collision = self.client.simGetCollisionInfo().has_collided
            self.client.simSetVehiclePose(current_pose, True)
            if not collision:
                self.target_position = target
                return
        self.target_position = np.array([20.0, 0.0, -4.0])

    def _update_state(self):
        assert self.client is not None
        k = self.client.simGetGroundTruthKinematics()
        self.pos = np.array([k.position.x_val, k.position.y_val, k.position.z_val])
        self.vel = np.array([k.linear_velocity.x_val, k.linear_velocity.y_val, k.linear_velocity.z_val])
        _, _, yaw = to_eularian_angles(k.orientation)
        self.yaw = yaw

    def get_state(self):
        rel_pos = self.target_position - self.pos
        kinematics = np.concatenate([
            self.pos, self.vel, 
            [math.cos(self.yaw), math.sin(self.yaw)], 
            rel_pos
        ]).astype(np.float32)
        
        dz_list = []
        for zone in self.active_dense_zones:
            d_xy = np.linalg.norm(self.pos[0:2] - zone["center"])
            rel_xy = zone["center"] - self.pos[0:2]
            dz_list.append((d_xy, rel_xy[0], rel_xy[1], zone["radius"]))
        dz_list.sort(key=lambda x: x[0])
        
        flat_dense = np.zeros(6, dtype=np.float32)
        for i in range(min(len(dz_list), 2)):
            flat_dense[i*3 : i*3+3] = [dz_list[i][1], dz_list[i][2], dz_list[i][3]]
            
        return np.concatenate([kinematics, flat_dense])

    def apply_action_physics(self, action):
        """
        底层的物理动作执行，供子类调用
        Returns: (cmd_vx, cmd_vz, cmd_yaw) (都是 float)
        """
        assert self.client is not None
        self.step_count += 1
        
        # 映射动作范围 (假设网络输出 tanh [-1, 1])
        cmd_vx = float(action[0] * MAX_LINEAR_SPEED)
        cmd_vy = float(action[1] * MAX_LINEAR_SPEED)
        cmd_vz = float(action[2] * MAX_LINEAR_SPEED)
        cmd_yaw_rate = float(action[3] * MAX_YAW_RATE)


        predicted_z = self.pos[2] + cmd_vz * self.dt
        if predicted_z > -0.5: 
            if cmd_vz > 0: # 如果是向下冲
                cmd_vz = 0.0 # 强制改为 0，或者改为负数(拉起)

        # 执行控制
        self.client.moveByVelocityAsync(
            vx=cmd_vx, 
            vy=cmd_vy, 
            vz=cmd_vz, 
            duration=self.dt, 
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=math.degrees(cmd_yaw_rate))
        ).join()
        
        self._update_state()
        return cmd_vx, cmd_vy, cmd_vz, cmd_yaw_rate

    def compute_normalization_stats(self, num_samples=NUM_SAMPLES):
        print("[Env] Collecting normalization stats (3D)...")
        states = []
        count = 0
        try:
            s = self.reset()
            states.append(s)
            while count < num_samples:
                if (count+1) % 500 == 0:  
                    print(f"  ... collected {count+1}/{num_samples}") 
                a = np.random.uniform(-1, 1, self.action_dim)
                s, _, done, _ = self.step(a) 
                states.append(s)
                count += 1
                if done: self.reset()
        except Exception as e:
            print(f"[Warning] Norm stats collection interrupted: {e}")
            
        states = np.array(states)
        self.state_mean = np.mean(states, axis=0)
        self.state_std = np.std(states, axis=0) + 1e-8
        print("[Env] Normalization stats computed.")

    def close(self):
        if self.client is not None:
            try:
                self.client.armDisarm(False)
                self.client.enableApiControl(False)
            except:
                pass
    
    def step(self, action):
        raise NotImplementedError("Subclasses must implement step() with specific reward logic.")