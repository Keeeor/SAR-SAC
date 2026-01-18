import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import random
import collections
import math
import argparse 
import sys      
import pygame   
import os  
import csv 
from torch.utils.tensorboard.writer import SummaryWriter 

# =================================================================
# 2D 通用环境配置
# =================================================================
MAX_STEPS_2D = 1000 
ARRIVE_DISTANCE_2D = 2.0 
BOUNDARY = 50.0 

RUN_NUMBER_2D = 2

# --- 训练时的验证参数 ---
VALIDATION_INTERVAL = 100  # 验证间隔
VALIDATION_RUNS = 100      # 验证次数

# --- 窗口大小 ---
WINDOW_WIDTH = 1000 
WINDOW_HEIGHT = 1000 
AGENT_SIZE_VIZ = 1.0 

# --- 物理和控制限制 (运动学模型) ---
MAX_YAW_RATE = math.pi / 2    # (rad/s)
MAX_LINEAR_SPEED = 3.0      # (m/s)

# --- 状态维度配置 ---
KINEMATICS_DIM_2D = 8 
ACTION_DIM_2D = 2  # [forward_speed, yaw_rate]

# 稠密区 (包含在状态中)
MAX_DENSE_ZONES_2D = 2 
ZONE_FEATURE_DIM_2D = 3   # [rel_x, rel_y, radius]
DENSE_ZONE_INFO_DIM_2D = MAX_DENSE_ZONES_2D * ZONE_FEATURE_DIM_2D 

# 最终状态维度 (运动学 + 稠密区)
STATE_DIM_2D = KINEMATICS_DIM_2D + DENSE_ZONE_INFO_DIM_2D 

# --- 通用训练配置 ---
BATCH_SIZE = 256 
LR = 1e-3 
GAMMA = 0.95 
TAU = 0.005 
HIDDEN_DIM = 256 
BUFFER_SIZE = 100000 
UPDATE_EVERY = 1 
UPDATE_AFTER = 1000 
NUM_UPDATES = 1 
TOTAL_MAX_EPISODES_2D = 2000 


# =================================================================
# 通用神经网络
# =================================================================

class GaussianPolicy(nn.Module): 
    def __init__(self, state_dim, action_dim, hidden_dim=HIDDEN_DIM): 
        super(GaussianPolicy, self).__init__() 
        self.fc1 = nn.Linear(state_dim, hidden_dim) 
        self.fc2 = nn.Linear(hidden_dim, hidden_dim) 
        self.fc3 = nn.Linear(hidden_dim, hidden_dim) 
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)  
        self.mean_linear = nn.Linear(hidden_dim, action_dim) 
        self.log_std_linear = nn.Linear(hidden_dim, action_dim) 
        self.action_dim = action_dim 
    def forward(self, state): 
        x = F.relu(self.fc1(state)) 
        x = F.relu(self.fc2(x)) 
        x = F.relu(self.fc3(x)) 
        x = F.relu(self.fc4(x)) 
        mean = self.mean_linear(x) 
        log_std = self.log_std_linear(x) 
        log_std = torch.clamp(log_std, min=-20, max=2) 
        return mean, log_std 
    def sample(self, state): 
        mean, log_std = self.forward(state) 
        std = log_std.exp() 
        normal = torch.distributions.Normal(mean, std) 
        x_t = normal.rsample()   
        y_t = torch.tanh(x_t) 
        action = y_t  
        log_prob = normal.log_prob(x_t) 
        log_prob -= torch.log(1 - y_t.pow(2) + 1e-6)  
        log_prob = log_prob.sum(1, keepdim=True) 
        return mean, log_std, action, log_prob 

class QNetwork(nn.Module): 
    def __init__(self, state_dim, action_dim, hidden_dim=HIDDEN_DIM): 
        super(QNetwork, self).__init__() 
        self.fc1 = nn.Linear(state_dim + action_dim, hidden_dim) 
        self.fc2 = nn.Linear(hidden_dim, hidden_dim) 
        self.fc3 = nn.Linear(hidden_dim, hidden_dim) 
        self.fc4 = nn.Linear(hidden_dim, hidden_dim) 
        self.fc5 = nn.Linear(hidden_dim, 1) 
    def forward(self, s, a): 
        x = torch.cat([s, a], dim=1) 
        x = torch.relu(self.fc1(x)) 
        x = torch.relu(self.fc2(x)) 
        x = torch.relu(self.fc3(x)) 
        x = torch.relu(self.fc4(x)) 
        return self.fc5(x) 
    
# 修改后的通用 Critic 类 (只负责一种 Q 值)
class IndependentCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(IndependentCritic, self).__init__()
        
        # Q1 architecture
        self.l1_q1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.l2_q1 = nn.Linear(hidden_dim, hidden_dim)
        self.l3_q1 = nn.Linear(hidden_dim, 1)
        
        # Q2 architecture (for Double Q-learning trick)
        self.l1_q2 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.l2_q2 = nn.Linear(hidden_dim, hidden_dim)
        self.l3_q2 = nn.Linear(hidden_dim, 1)

    def forward(self, state, action):
        xu = torch.cat([state, action], 1)
        
        x1 = F.relu(self.l1_q1(xu))
        x1 = F.relu(self.l2_q1(x1))
        q1 = self.l3_q1(x1)
        
        x2 = F.relu(self.l1_q2(xu))
        x2 = F.relu(self.l2_q2(x2))
        q2 = self.l3_q2(x2)
        
        return q1, q2

# =================================================================
# 2D 模拟环境 (基类)
# =================================================================
class BaseSimple2DEnv: 
    def __init__(self, render_mode=False): 
        # 基础配置
        self.state_dim = STATE_DIM_2D 
        self.action_dim = ACTION_DIM_2D 
        self.dt = 0.1 # 物理步长时间
        
        # 运动学
        self.pos = np.zeros(2, dtype=np.float32) 
        self.vel = np.zeros(2, dtype=np.float32) 
        self.heading = 0.0 # 无人机朝向 (弧度)
        
        # 目标
        self.target_position = np.zeros(2, dtype=np.float32) 
        
        # --- 固定障碍 (您的 4 个) ---
        self.fixed_obstacles = [ 
            # {"center": np.array([25.0, 25.0]), "radius": 5.0},  # 右上
            {"center": np.array([-25.0, 25.0]), "radius": 7.5}, # 左上
            {"center": np.array([25.0, -25.0]), "radius": 7.5}, # 右下
            # {"center": np.array([-25.0, -25.0]), "radius": 5.0}, # 左下
        ]

        # --- 区域边界 ---
        self.EDGE = 10.0 # 边界距离
        self.DENSE_ZONE_NUMBER = 4

        # --- 稠密区生成参数 (更小, 更均匀) ---
        self.DENSE_ZONE_MIN_RADIUS = 4.0
        self.DENSE_ZONE_MAX_RADIUS = 6.0
        
        # 红框: 4个稠密区生成象限 (您的 "风车" 布局)
        self.DENSE_ZONE_QUADRANTS = [
            {'x': [-BOUNDARY + self.EDGE, 5.0], 'y': [5.0, BOUNDARY- self.EDGE]}, # Q1: 左上
            {'x': [5.0, BOUNDARY - self.EDGE], 'y': [-5.0, BOUNDARY - self.EDGE]}, # Q2: 右上 (您的定义)
            {'x': [-5.0, BOUNDARY - self.EDGE], 'y': [-BOUNDARY + self.EDGE, -5.0]}, # Q3: 右下 (您的定义)
            {'x': [-BOUNDARY + self.EDGE, -5.0], 'y': [-BOUNDARY + self.EDGE, 5.0]}  # Q4: 左下 (您的定义)
        ]
        
        self.active_dense_zones = [] # 本轮激活的稠密区

        # --- 生成点约束 ---
        self.MIN_SPAWN_DISTANCE = 50.0

        # 归一化 (环境只负责计算，Agent负责存储)
        self.state_mean = None 
        self.state_std = None 
        
        # 步数
        self.step_count = 0 
        self.last_distance = 0.0 

        # Pygame 可视化
        self.render_mode = render_mode 
        self.screen = None 
        self.clock = None 
        self.WINDOW_WIDTH = WINDOW_WIDTH    
        self.WINDOW_HEIGHT = WINDOW_HEIGHT  
        self.SCALE = self.WINDOW_WIDTH / (2 * BOUNDARY) 

        if self.render_mode: 
            pygame.init() 
            self.screen = pygame.display.set_mode((self.WINDOW_WIDTH, self.WINDOW_HEIGHT)) 
            pygame.display.set_caption("2D C-SAC - UAV Model") 
            self.clock = pygame.time.Clock() 
    
    # --- 辅助函数: 检查点是否安全 ---
    def _is_position_safe(self, pos, check_dense_zones=True):
        # 检查固定障碍
        for obs in self.fixed_obstacles:
            if np.linalg.norm(pos - obs["center"]) <= (obs["radius"] + 1.0): # 1.0 缓冲
                return False
        
        # (可选) 检查稠密区
        if check_dense_zones:
            for zone in self.active_dense_zones:
                if np.linalg.norm(pos - zone["center"]) <= (zone["radius"] + 1.0): # 1.0 缓冲
                    return False
        return True

    def _to_pygame_coords(self, pos): 
        px = int(pos[0] * self.SCALE + self.WINDOW_WIDTH / 2) 
        py = int(-pos[1] * self.SCALE + self.WINDOW_HEIGHT / 2) 
        return (px, py) 

    def _scale_radius(self, radius): 
        return int(radius * self.SCALE) 
    
    def render_agent(self): 
        if self.screen is None: 
            return 
        p1_local = np.array([AGENT_SIZE_VIZ, 0])             # 鼻子
        p2_local = np.array([-AGENT_SIZE_VIZ/2, AGENT_SIZE_VIZ/2]) # 左翼
        p3_local = np.array([-AGENT_SIZE_VIZ/2, -AGENT_SIZE_VIZ/2]) # 右翼
        rot = np.array([ 
            [math.cos(self.heading), -math.sin(self.heading)], 
            [math.sin(self.heading), math.cos(self.heading)] 
        ])
        p1_world = rot.dot(p1_local) + self.pos 
        p2_world = rot.dot(p2_local) + self.pos 
        p3_world = rot.dot(p3_local) + self.pos 
        p1_pygame = self._to_pygame_coords(p1_world) 
        p2_pygame = self._to_pygame_coords(p2_world) 
        p3_pygame = self._to_pygame_coords(p3_world) 
        pygame.draw.polygon(self.screen, (0, 0, 255), [p1_pygame, p2_pygame, p3_pygame]) 

    def render(self): 
        if not self.render_mode or self.screen is None: 
            return 
        for event in pygame.event.get(): 
            if event.type == pygame.QUIT: 
                print("Visualization window closed by user.") 
                self.close() 
                sys.exit()  
        
        self.screen.fill((255, 255, 255)) 
        for obstacle in self.fixed_obstacles: 
            pygame.draw.circle( 
                self.screen, (100, 100, 100),  
                self._to_pygame_coords(obstacle["center"]), 
                self._scale_radius(obstacle["radius"]) 
            )
        for zone in self.active_dense_zones: 
            pygame.draw.circle( 
                self.screen, (255, 230, 180),  
                self._to_pygame_coords(zone["center"]), 
                self._scale_radius(zone["radius"]) 
            )
        pygame.draw.circle(self.screen, (0, 255, 0),  
            self._to_pygame_coords(self.target_position), 
            self._scale_radius(ARRIVE_DISTANCE_2D)) 
        self.render_agent() 
        pygame.display.flip()  
        if self.clock is not None: 
            self.clock.tick(60)  
    
    def close(self): 
        if self.screen is not None: 
            pygame.quit() 
            self.screen = None 

    def reset(self): 
        self.vel = np.zeros(2, dtype=np.float32) 
        self.step_count = 0 
        self.heading = np.random.uniform(-math.pi, math.pi) 
        
        # --- 1. 稠密区: 轮换生成, 且避开固定障碍 ---
        self.active_dense_zones = []
        for i in range(self.DENSE_ZONE_NUMBER):
            
            # 轮换象限
            quad = self.DENSE_ZONE_QUADRANTS[i % 4] 

            x_min, x_max = quad['x']
            y_min, y_max = quad['y']
            
            # 尝试 20 次以找到一个安全的位置
            for _ in range(20): 
                # (添加 3.0 的内边距)
                zone_x = np.random.uniform(x_min + 3.0, x_max - 3.0) 
                zone_y = np.random.uniform(y_min + 3.0, y_max - 3.0)
                zone_center = np.array([zone_x, zone_y])
                zone_radius = np.random.uniform(self.DENSE_ZONE_MIN_RADIUS, self.DENSE_ZONE_MAX_RADIUS)
                
                # 检查是否与固定障碍重叠
                is_safe_from_obs = True
                for obs in self.fixed_obstacles:
                    dist = np.linalg.norm(zone_center - obs["center"])
                    if dist < (zone_radius + obs["radius"] + 1.0): # 1.0 安全缓冲
                        is_safe_from_obs = False
                        break
                
                if is_safe_from_obs:
                    self.active_dense_zones.append({
                        "center": zone_center,
                        "radius": zone_radius
                    })
                    break # 成功, 跳到下一个

        # --- 2. 出生点: 随机生成, 避开所有障碍 ---
        while True: 
            pos_x = np.random.uniform(-BOUNDARY + 5.0, BOUNDARY - 5.0)
            pos_y = np.random.uniform(-BOUNDARY + 5.0, BOUNDARY - 5.0)
            self.pos = np.array([pos_x, pos_y], dtype=np.float32)
            
            # 检查是否安全 (同时避开固定障碍和新生成的稠密区)
            if self._is_position_safe(self.pos, check_dense_zones=True): 
                break 
        
        # --- 3. 目的地: 随机生成, 避开障碍, 且距离 > 50 ---
        while True: 
            target_x = np.random.uniform(-BOUNDARY + 5.0, BOUNDARY - 5.0)
            target_y = np.random.uniform(-BOUNDARY + 5.0, BOUNDARY - 5.0)
            self.target_position = np.array([target_x, target_y], dtype=np.float32)
            
            # 检查距离约束
            dist_to_spawn = np.linalg.norm(self.pos - self.target_position)
            
            # 检查安全约束
            is_safe = self._is_position_safe(self.target_position, check_dense_zones=True) 
            
            if is_safe and (dist_to_spawn > self.MIN_SPAWN_DISTANCE): 
                break
        
        s = self.get_state() 
        self.last_distance = np.linalg.norm(self.pos - self.target_position) 
        self.render()  
        return s 

    def get_state(self): 
        rel_pos = self.target_position - self.pos 
        heading_cos = math.cos(self.heading) 
        heading_sin = math.sin(self.heading) 
        kinematics_state = np.concatenate([ 
            self.pos,  
            self.vel,  
            np.array([heading_cos, heading_sin]),  
            rel_pos 
        ]).astype(np.float32) 
        
        assert kinematics_state.shape[0] == KINEMATICS_DIM_2D 

        dense_zone_info = np.zeros(DENSE_ZONE_INFO_DIM_2D, dtype=np.float32) 
        distances_and_zones = [] 
        for zone in self.active_dense_zones: 
            rel_center = zone["center"] - self.pos 
            dist = np.linalg.norm(rel_center) 
            zone_data = np.array([rel_center[0], rel_center[1], zone["radius"]], dtype=np.float32) 
            distances_and_zones.append((dist, zone_data)) 
            
        distances_and_zones.sort(key=lambda x: x[0]) 
        
        for i in range(min(len(distances_and_zones), MAX_DENSE_ZONES_2D)): 
            zone_data = distances_and_zones[i][1] 
            start_idx = i * ZONE_FEATURE_DIM_2D 
            end_idx = (i + 1) * ZONE_FEATURE_DIM_2D 
            dense_zone_info[start_idx:end_idx] = zone_data 

        s = np.concatenate([kinematics_state, dense_zone_info], axis=0) 
        
        assert s.shape[0] == STATE_DIM_2D, f"State dimension mismatch: expected {STATE_DIM_2D}, got {s.shape[0]}" 
        return s 

    def is_in_fixed_obstacle(self, position): 
        for obstacle in self.fixed_obstacles: 
            dist = np.linalg.norm(position - obstacle["center"]) 
            if dist <= obstacle["radius"]: 
                return True 
        return False 
    
    def is_in_dense_zone(self, position): 
        for zone in self.active_dense_zones: 
            dist = np.linalg.norm(position - zone["center"]) 
            if dist <= zone["radius"]: 
                return True 
        return False 

    def step(self, action): 
        # --- 这个方法必须在子类中被覆盖 (override) ---
        raise NotImplementedError("The 'step' method must be implemented by a subclass (SRA_CSAC_Env or Baseline_Env)")

    def compute_normalization_stats(self, num_samples=5000): 
        print(f"Collecting {num_samples} samples for normalization...") 
        states = [] 
        # 临时关闭渲染以加速
        original_render_mode = self.render_mode
        if self.render_mode:
            self.render_mode = False
            
        try:
            s = self.reset() 
            states.append(s) 
            
            for i in range(num_samples): 
                if (i+1) % 500 == 0:  
                    print(f"  ... collected {i+1}/{num_samples}") 
                
                # 直接使用子类中已实现的 .step() 方法
                random_action = np.random.uniform(-1.0, 1.0, self.action_dim)  
                s2, r, done, info = self.step(random_action)  
                
                states.append(s2) 
                if done: 
                    s2 = self.reset() 
                    states.append(s2) 
        
        finally:
            # 无论如何都要恢复渲染模式
            if original_render_mode:
                self.render_mode = True
        # --- 修复结束 ---

        states_array = np.array(states, dtype=np.float32) 
        
        # 将计算出的统计数据存储在 *主* 环境实例中
        self.state_mean = np.mean(states_array, axis=0) 
        self.state_std = np.std(states_array, axis=0) 
        self.state_std[self.state_std < 1e-8] = 1e-8  
        print("Normalization stats computed.")


# common_env_utils.py (Addition)

# =================================================================
# 随机种子设置工具 (已在之前应用户要求添加，用于测试)
# =================================================================
def set_seed(seed):
    """固定所有主要的随机性来源，确保结果可重复"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

# =================================================================
# 离线验证辅助函数 (用于 train_2d)
# =================================================================
def validate_agent(env_instance, agent_instance, validation_runs):
    """执行固定次数的确定性验证运行，获取无偏的成功率（Val_SR）。"""
    validation_success = []
    # 临时关闭渲染以加速
    original_render_mode = env_instance.render_mode
    env_instance.render_mode = False 
    
    # 确保只使用确定性策略
    agent_instance.policy.eval() 

    for _ in range(validation_runs):
        s_raw = env_instance.reset()
        env_instance.step_count = 0
        s_norm = agent_instance.normalize_state(s_raw)
        done = False
        hit_done = False
        
        for step in range(MAX_STEPS_2D):
            # 使用确定性策略 (evaluate=True)
            a = agent_instance.select_action(s_norm, evaluate=True)
            s2_raw, r, done, info = env_instance.step(a)
            s_norm = agent_instance.normalize_state(s2_raw)
            
            if done:
                validation_success.append(1 if info.get("arrive", False) else 0)
                hit_done = True
                break

            if not hit_done:
                validation_success.append(0) # 视为超时失败
        
    # 恢复状态
    env_instance.render_mode = original_render_mode
    agent_instance.policy.train()
    print(f"Validation sample size: {len(validation_success)}")
    
    return np.mean(validation_success) if validation_success else 0.0