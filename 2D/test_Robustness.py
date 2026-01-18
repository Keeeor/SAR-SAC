# test_Robustness.py

import os
import sys
import importlib.util
import argparse
import numpy as np
import torch
import csv
import math
import random
import copy
from common_env_utils import BOUNDARY, MAX_LINEAR_SPEED, MAX_YAW_RATE

# [规则执行] 强制使用 cuda:1
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

# =================================================================
# 1. 动态导入模块
# =================================================================
def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None:
        raise ImportError(f"Could not load spec from '{file_path}'")
    
    if spec.loader is None:
        raise ImportError(f"Spec created but loader is None for '{file_path}'")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        print(f"[Error] Failed to import module {module_name}: {e}")
        sys.exit(1)
    return module

# =================================================================
# 2. 难度配置器 (针对稠密区数量调整)
# =================================================================
class EnvironmentConfigurator:
    def __init__(self, base_env):
        self.env = base_env
        
        # 定义完整的固定障碍列表 (按你的描述)
        # 0: 右上, 1: 左上, 2: 右下, 3: 左下
        self.full_fixed_obstacles = [
            {"center": np.array([25.0, 25.0]), "radius": 5.0},   # 0
            {"center": np.array([-25.0, 25.0]), "radius": 7.5},  # 1 (训练用)
            {"center": np.array([25.0, -25.0]), "radius": 7.5},  # 2 (训练用)
            {"center": np.array([-25.0, -25.0]), "radius": 5.0}, # 3
        ]
        
        # 训练时使用的子集 (左上 + 右下)
        self.training_obstacles = [
            self.full_fixed_obstacles[1],
            self.full_fixed_obstacles[2]
        ]

    def set_difficulty(self, level):
        print(f"\n>>> Setting Environment Difficulty: Level {level}")
        
        # [策略] 固定障碍始终保持训练时的 2 个，不作为变量
        self.env.fixed_obstacles = copy.deepcopy(self.training_obstacles)
        
        if level == 2:
            self.env.DENSE_ZONE_NUMBER = 2    
        elif level == 3:
            self.env.DENSE_ZONE_NUMBER = 3
        elif level == 4:
            self.env.DENSE_ZONE_NUMBER = 4
        elif level == 5:
            self.env.DENSE_ZONE_NUMBER = 5
        elif level == 6:
            self.env.DENSE_ZONE_NUMBER = 6
        elif level == 7:
            self.env.DENSE_ZONE_NUMBER = 7
        elif level == 8:
            self.env.DENSE_ZONE_NUMBER = 8

        else:
            print(f"[Error] Unknown level: {level}")
            sys.exit(1)

# =================================================================
# 3. 测试主逻辑
# =================================================================
def run_robustness_test(model_path, source_file, level, test_episodes=200):
    print(f"[Info] Loading module from: {source_file}")
    sra_module = load_module_from_path("SRA_CSAC_2d", source_file)
    
    # 初始化环境
    env = sra_module.Simple2DEnv(render_mode=False)
    
    # 实例化 Agent
    AgentClass = sra_module.SACAgent
        
    agent = AgentClass(env.state_dim, env.action_dim)
    
    print(f"[Info] Loading checkpoint: {model_path}")
    try:
        agent.load_checkpoint(model_path)
    except Exception as e:
        print(f"[Error] Failed to load checkpoint: {e}")
        return

    # 配置难度
    configurator = EnvironmentConfigurator(env)
    configurator.set_difficulty(level)
    
    # 准备日志
    run_dir = "Robustness_Test"
    os.makedirs(run_dir, exist_ok=True)
    csv_path = os.path.join(run_dir, f"test_robustness_Level_{level}.csv")
    
    # 统计变量
    all_success = []
    all_costs = []
    all_cost_frequency = []
    all_rewards = []
    all_steps = []
    
    csv_header = ["episode", "target_x", "target_y", "reward_sum", "energy_sum", 
                  "avg_reward", "cost_rate", "cost_frequency", "success", "collision", "timeout", 
                  "steps"]

    print(f"--- Starting Test for Level {level} ({test_episodes} episodes) ---")
    
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)
        
        for ep in range(test_episodes):
            # [关键修改] 随机洗牌象限列表
            # 这样当 DENSE_ZONE_NUMBER < 4 时，取前N个就等于随机选N个象限
            if hasattr(env, 'DENSE_ZONE_QUADRANTS'):
                random.shuffle(env.DENSE_ZONE_QUADRANTS)
            
            s_raw = env.reset()
            s_norm = agent.normalize_state(s_raw)
            
            ep_reward = 0.0; ep_cost = 0.0; ep_steps = 0; energy_sum = 0.0
            ep_had_cost = False; done = False; info = {}
            
            for step in range(1000):
                a = agent.select_action(s_norm, evaluate=True)
                
                # 兼容返回值
                step_result = env.step(a)
                if len(step_result) == 5: s2_raw, r, c, done, info = step_result
                else: s2_raw, r, done, info = step_result
                
                s2_norm = agent.normalize_state(s2_raw)
                
                cost_event = info.get("cost_event", 0.0)
                if cost_event > 0: ep_had_cost = True
                
                ep_reward += r
                ep_cost += cost_event
                ep_steps += 1
                energy_sum += info.get("energy", 0.0)
                
                s_norm = s2_norm
                if done: break
            
            # 统计
            success = int(info.get("arrive", False))
            collision = int(info.get("collision", False))
            timeout = int(info.get("timeout", False))
            avg_ep_reward = ep_reward / ep_steps
            avg_ep_cost_rate = ep_cost / ep_steps
            ep_cost_freq_val = 1.0 if ep_had_cost else 0.0
            
            all_success.append(success)
            all_costs.append(avg_ep_cost_rate)
            all_cost_frequency.append(ep_cost_freq_val)
            all_rewards.append(ep_reward)
            all_steps.append(ep_steps)
            
            if (ep + 1) % 20 == 0:
                print(f"[Level {level} Ep{ep}] R={ep_reward:.1f}, C_Freq={ep_cost_freq_val}, Succ={success}")
            
            log_data = [ep, env.target_position[0], env.target_position[1], 
                        ep_reward, energy_sum, avg_ep_reward, avg_ep_cost_rate, 
                        ep_cost_freq_val, success, collision, timeout, 
                        ep_steps]
            writer.writerow([f"{x:.4f}" if isinstance(x, float) else x for x in log_data])
            f.flush()

    # 汇总
    summary_stats = {
        "avg_sr": np.mean(all_success),
        "avg_cost_rate": np.mean(all_costs),
        "avg_cost_freq": np.mean(all_cost_frequency),
        "avg_reward": np.mean(all_rewards),
        "avg_steps": np.mean(all_steps)
    }
    
    print(f"\n=== Level {level} Summary ===")
    print(f"Avg Success Rate: {summary_stats['avg_sr']:.4f}")
    print(f"Avg Cost Rate:    {summary_stats['avg_cost_rate']:.4f}")
    print(f"Avg Cost Freq:    {summary_stats['avg_cost_freq']:.4f}")
    print(f"Avg Reward:       {summary_stats['avg_reward']:.2f}")
    print(f"Avg Steps:        {summary_stats['avg_steps']:.2f}")
    
    try:
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([]) 
            writer.writerow(["---", "Summary Metrics", "---"])
            writer.writerow(["Metric", "Average_Value"])
            writer.writerow(["Avg_Success_Rate", f"{summary_stats['avg_sr']:.4f}"])
            writer.writerow(["Avg_Cost_Rate (Severity)", f"{summary_stats['avg_cost_rate']:.4f}"])
            writer.writerow(["Avg_Cost_Frequency (Reliability)", f"{summary_stats['avg_cost_freq']:.4f}"])
            writer.writerow(["Avg_Reward_Sum", f"{summary_stats['avg_reward']:.2f}"])
            writer.writerow(["Avg_Steps", f"{summary_stats['avg_steps']:.1f}"])
        print(f"Results saved to {csv_path}")
    except Exception as e:
        print(f"Error appending summary: {e}")
    
    env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Robustness Test for SRA-CSAC")
    
    parser.add_argument("--level", type=int, required=True, choices=[ 2, 3, 4, 5, 6 , 7 , 8], help="Difficulty (2-8)")
    parser.add_argument("--source", type=str, default="SRA_SAC_2d.py", help="Path to Agent script")
    parser.add_argument("--model", type=str, default="SRA_SAC_2d_1/models/best_VAL_SR_ep1600.pth",)
    parser.add_argument("--episodes", type=int, default=200)
    
    args = parser.parse_args()
    
    if not os.path.exists(args.source): print(f"Error: Source '{args.source}' not found.")
    elif not os.path.exists(args.model): print(f"Error: Model '{args.model}' not found.")
    else: run_robustness_test(args.model, args.source, args.level, args.episodes)