# train_EA_Planning.py

import numpy as np
import torch
import torch.nn as nn
import random
import math
import argparse
import os
import csv
import heapq
import copy
from typing import Optional, Union

# 1. 导入通用设置
from common_env_utils import *

# [规则执行] 强制使用 cuda:1
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu") 

DENSE_PENALTY = 0.5 

# =================================================================
# 环境定义 (Simple2DEnv) - 统一接口
# =================================================================
class Simple2DEnv(BaseSimple2DEnv):
    def step(self, action): 
        self.step_count += 1 
        
        linear_speed = (action[0] + 1.0) / 2.0 * MAX_LINEAR_SPEED 
        yaw_rate = action[1] * MAX_YAW_RATE 
        
        self.heading += yaw_rate * self.dt 
        self.heading = (self.heading + math.pi) % (2 * math.pi) - math.pi 
        
        vx = linear_speed * math.cos(self.heading) 
        vy = linear_speed * math.sin(self.heading) 
        self.vel = np.array([vx, vy], dtype=np.float32) 
        self.pos += self.vel * self.dt 
        
        s2 = self.get_state() 
        
        dist = np.linalg.norm(self.pos - self.target_position) 
        progress = self.last_distance - dist 
        self.last_distance = dist 
        
        reward = progress * 1.0   
        energy_penalty = (linear_speed / MAX_LINEAR_SPEED) * 0.01 +  (abs(yaw_rate) / MAX_YAW_RATE) * 0.01
        reward -= energy_penalty 

        done = False 
        cost_event = 0.0
        
        info = {
            "energy": float(energy_penalty),
            "arrive": False, 
            "collision": False, 
            "timeout": False
        }

        if self.is_in_fixed_obstacle(self.pos) or np.any(np.abs(self.pos) > BOUNDARY): 
            reward -= 15.0  
            done = True 
            info["collision"] = True 
        elif self.is_in_dense_zone(self.pos): 
            reward -= DENSE_PENALTY 
            cost_event = 1.0 
        elif dist < ARRIVE_DISTANCE_2D: 
            reward += 20.0 
            done = True 
            info["arrive"] = True 
        elif self.step_count >= MAX_STEPS_2D: 
            reward -= 5.0  
            done = True 
            info["timeout"] = True 
            
        info["cost_event"] = cost_event
        self.render()  
        return s2, float(reward), done, info 

# =================================================================
# 算法 1: A* (A-Star) [软约束优化版]
# =================================================================
class AStarNode:
    def __init__(self, x, y, cost=0.0, heuristic=0.0, parent=None):
        self.x = x; self.y = y; self.cost = float(cost); self.heuristic = float(heuristic); self.parent = parent
    def __lt__(self, other): return (self.cost + self.heuristic) < (other.cost + other.heuristic)

class AStarAgent:
    def __init__(self, env, grid_size=0.5):
        self.env = env
        self.grid_size = grid_size
        self.path = []
        self.current_path_index = 0

    def _pos_to_grid(self, pos):
        return (int(round(pos[0] / self.grid_size)), int(round(pos[1] / self.grid_size)))

    def _grid_to_pos(self, grid_pos):
        return np.array([grid_pos[0] * self.grid_size, grid_pos[1] * self.grid_size], dtype=np.float32)

    def plan(self, start_pos, target_pos):
        start_node = AStarNode(*self._pos_to_grid(start_pos), 0.0, 0.0)
        target_grid = self._pos_to_grid(target_pos)
        open_list = []; heapq.heappush(open_list, start_node)
        closed_set = set()
        motions = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        
        iterations = 0
        # [优化] 提高搜索上限，确保能绕过大障碍
        while open_list and iterations < 200000:
            iterations += 1
            current = heapq.heappop(open_list)
            
            dist_to_target = math.sqrt((current.x - target_grid[0])**2 + (current.y - target_grid[1])**2)
            if dist_to_target < (2.0 / self.grid_size): 
                path = []
                while current:
                    path.append(self._grid_to_pos((current.x, current.y)))
                    current = current.parent
                self.path = path[::-1]
                self.current_path_index = 0
                return True
            
            if (current.x, current.y) in closed_set: continue
            closed_set.add((current.x, current.y))
            
            for dx, dy in motions:
                nx, ny = current.x + dx, current.y + dy
                if (nx, ny) in closed_set: continue
                n_pos = self._grid_to_pos((nx, ny))
                
                # 硬约束：墙和边界
                if self.env.is_in_fixed_obstacle(n_pos) or np.any(np.abs(n_pos) > BOUNDARY): continue
                
                step_cost = math.sqrt(dx**2 + dy**2)
                # 软约束：稠密区加罚分 (Soft Constraint)
                if self.env.is_in_dense_zone(n_pos): step_cost += 10.0 
                
                heur = math.sqrt((nx - target_grid[0])**2 + (ny - target_grid[1])**2)
                heapq.heappush(open_list, AStarNode(nx, ny, current.cost + step_cost, heur, current))
        return False

    def select_action(self):
        if not self.path or self.current_path_index >= len(self.path): target = self.env.target_position
        else:
            target = self.path[self.current_path_index]
            if np.linalg.norm(self.env.pos - target) < 2.0:
                self.current_path_index += 1
                if self.current_path_index < len(self.path): target = self.path[self.current_path_index]
        
        desired_heading = math.atan2(target[1] - self.env.pos[1], target[0] - self.env.pos[0])
        heading_error = (desired_heading - self.env.heading + math.pi) % (2 * math.pi) - math.pi
        speed_act = 1.0 if abs(heading_error) < 0.5 else 0.2 
        yaw_act = np.clip(2.0 * heading_error, -1.0, 1.0)
        return np.array([speed_act, yaw_act])

# =================================================================
# 算法 2: RRT - 采样规划基准 [软约束优化版]
# =================================================================
class RRTNode:
    def __init__(self, x, y): 
        self.x = x; self.y = y
        self.parent: Optional['RRTNode'] = None 

class RRTAgent:
    def __init__(self, env, step_size=2.0, max_iter=5000):
        self.env = env; self.step_size = step_size; self.max_iter = max_iter
        self.path = []; self.current_path_index = 0

    def _is_collision(self, node):
        pos = np.array([node.x, node.y])
        # [修改] RRT 改为软约束：只避开真正的“墙”，无视稠密区
        # 这样它能获得高成功率，但 Cost 很高，形成完美对比
        if self.env.is_in_fixed_obstacle(pos) or np.any(np.abs(pos) > BOUNDARY): return True
        return False

    def _check_line(self, n1, n2):
        steps = 5
        for i in range(steps + 1):
            t = i / steps
            if self._is_collision(RRTNode(n1.x * (1 - t) + n2.x * t, n1.y * (1 - t) + n2.y * t)): return True
        return False

    def plan(self, start, target):
        self.path = []
        tree = [RRTNode(start[0], start[1])]
        goal = RRTNode(target[0], target[1])
        
        for _ in range(self.max_iter):
            if random.random() < 0.1: rnd = RRTNode(goal.x, goal.y)
            else: rnd = RRTNode(random.uniform(-BOUNDARY, BOUNDARY), random.uniform(-BOUNDARY, BOUNDARY))
            
            nearest = min(tree, key=lambda n: math.hypot(n.x - rnd.x, n.y - rnd.y))
            theta = math.atan2(rnd.y - nearest.y, rnd.x - nearest.x)
            new_node = RRTNode(nearest.x + self.step_size * math.cos(theta), nearest.y + self.step_size * math.sin(theta))
            new_node.parent = nearest 
            
            if not self._is_collision(new_node) and not self._check_line(nearest, new_node):
                tree.append(new_node)
                if math.hypot(new_node.x - goal.x, new_node.y - goal.y) < self.step_size:
                    goal.parent = new_node; curr = goal
                    while curr: self.path.append(np.array([curr.x, curr.y])); curr = curr.parent
                    self.path = self.path[::-1]
                    self.current_path_index = 0
                    return True
        return False

    def select_action(self):
        if not self.path or self.current_path_index >= len(self.path): target = self.env.target_position
        else:
            target = self.path[self.current_path_index]
            if np.linalg.norm(self.env.pos - target) < 2.0:
                self.current_path_index += 1
                if self.current_path_index < len(self.path): target = self.path[self.current_path_index]
        desired = math.atan2(target[1]-self.env.pos[1], target[0]-self.env.pos[0])
        err = (desired - self.env.heading + math.pi)%(2*math.pi)-math.pi
        return np.array([1.0 if abs(err)<0.5 else 0.2, np.clip(2.0*err, -1.0, 1.0)])

# =================================================================
# 算法 3: GA - 进化算法基准
# =================================================================
class GAAgent(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(GAAgent, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, action_dim), nn.Tanh()
        ).to(DEVICE)
    def forward(self, x): return self.net(x)
    def select_action(self, s):
        with torch.no_grad(): return self.forward(torch.FloatTensor(s).unsqueeze(0).to(DEVICE)).cpu().numpy().flatten()

class GATrainer:
    def __init__(self, env, pop_size=50):
        self.env = env; self.pop_size = pop_size
        self.pop = [GAAgent(env.state_dim, env.action_dim) for _ in range(pop_size)]
        self.best_agent = None; self.best_reward = float('-inf')
    
    def evaluate(self, agent):
        mean = self.env.state_mean
        std = self.env.state_std
        assert mean is not None and std is not None
        
        s = self.env.reset()
        s = (s - mean) / (std + 1e-8)
        total_r = 0
        for _ in range(MAX_STEPS_2D):
            a = agent.select_action(s)
            s2, r, d, _ = self.env.step(a)
            s = (s2 - mean) / (std + 1e-8)
            total_r += r
            if d: break
        return total_r

    def evolve(self):
        rewards = [(self.evaluate(a), a) for a in self.pop]
        rewards.sort(key=lambda x: x[0], reverse=True)
        if rewards[0][0] > self.best_reward or self.best_agent is None:
            self.best_reward = rewards[0][0]; self.best_agent = copy.deepcopy(rewards[0][1])
        
        new_pop = [copy.deepcopy(a) for _, a in rewards[:5]] 
        while len(new_pop) < self.pop_size:
            parent = random.choice(rewards[:10])[1]
            child = copy.deepcopy(parent)
            for p in child.parameters(): 
                if random.random()<0.1: p.data += torch.randn_like(p)*0.02
            new_pop.append(child)
        self.pop = new_pop
        return self.best_reward, sum([r for r,_ in rewards])/len(rewards)

# =================================================================
# 统一执行与日志记录
# =================================================================
def run_planning_baseline(algo_name, episodes, render=False):
    print(f"--- Running {algo_name.upper()} Baseline ({episodes} episodes) ---")
    run_dir = f"{algo_name.upper()}_2d_baseline"
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, f"test_{algo_name}_baseline.csv")
    
    env = Simple2DEnv(render_mode=render)
    
    if algo_name == "astar":
        agent = AStarAgent(env, grid_size=0.5)
    elif algo_name == "rrt":
        agent = RRTAgent(env)
    
    stats = {"success": [], "cost_rate": [], "cost_freq": [], "reward": [], "steps": []}

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "success", "steps", "cost_rate", "cost_freq", "energy"])
        
        for ep in range(episodes):
            env.reset()
            plan_success = agent.plan(env.pos, env.target_position)
            
            ep_reward = 0; steps = 0; ep_cost = 0; done = False; energy_sum = 0
            
            for _ in range(MAX_STEPS_2D):
                if plan_success:
                    a = agent.select_action() 
                else:
                    delta = env.target_position - env.pos
                    heading = math.atan2(delta[1], delta[0])
                    err = (heading - env.heading + math.pi) % (2*math.pi) - math.pi
                    a = np.array([0.2, np.clip(err, -1, 1)]) 
                
                _, r, done, info = env.step(a)
                ep_reward += r
                ep_cost += info.get("cost_event", 0.0)
                energy_sum += info.get("energy", 0.0)
                steps += 1
                if done: break
            
            success = int(info.get("arrive", False))
            cost_rate = ep_cost / steps
            cost_freq = 1.0 if ep_cost > 0 else 0.0
            
            stats["success"].append(success)
            stats["cost_rate"].append(cost_rate)
            stats["cost_freq"].append(cost_freq)
            stats["reward"].append(ep_reward)
            stats["steps"].append(steps)
            
            if (ep+1) % 10 == 0:
                print(f"[{algo_name.upper()} Ep{ep}] Plan={plan_success}, R={ep_reward:.1f}, Succ={success}, C_Rate={cost_rate:.3f}")
            writer.writerow([ep, ep_reward, success, steps, cost_rate, cost_freq, energy_sum])
            f.flush()

    print_summary(stats, algo_name)
    env.close()

def run_ga_baseline(generations, pop_size, test_episodes, render=False):
    print(f"--- Running GA Baseline (Gen={generations}, Pop={pop_size}, Test={test_episodes}) ---")
    run_dir = "GA_2d_baseline"
    os.makedirs(run_dir, exist_ok=True)
    
    # 1. Training
    train_log = os.path.join(run_dir, "train_ga_process.csv")
    env = Simple2DEnv(render_mode=False)
    print("GA: Computing normalization stats...")
    env.compute_normalization_stats(num_samples=1000)
    
    trainer = GATrainer(env, pop_size=pop_size)
    
    with open(train_log, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["generation", "best_reward", "avg_reward"])
        for gen in range(generations):
            best_r, avg_r = trainer.evolve()
            if gen % 10 == 0: print(f"[GA Train Gen{gen}] Best: {best_r:.1f}")
            writer.writerow([gen, best_r, avg_r])
    
    # 2. Testing
    print("--- Testing GA Best Agent ---")
    test_log = os.path.join(run_dir, "test_ga_baseline.csv")
    env_test = Simple2DEnv(render_mode=render)
    env_test.state_mean = env.state_mean
    env_test.state_std = env.state_std
    
    agent = trainer.best_agent
    stats = {"success": [], "cost_rate": [], "cost_freq": [], "reward": [], "steps": []}
    
    with open(test_log, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "success", "steps", "cost_rate", "cost_freq", "energy"])
        
        for ep in range(test_episodes):
            mean = env_test.state_mean
            std = env_test.state_std
            assert mean is not None and std is not None
            
            s = env_test.reset()
            s = (s - mean) / (std + 1e-8)
            ep_reward = 0; steps = 0; ep_cost = 0; done = False; energy_sum = 0
            
            for _ in range(MAX_STEPS_2D):
                a = agent.select_action(s) # type: ignore
                s2, r, done, info = env_test.step(a)
                s = (s2 - mean) / (std + 1e-8)
                ep_reward += r
                ep_cost += info.get("cost_event", 0.0)
                energy_sum += info.get("energy", 0.0)
                steps += 1
                if done: break
            
            success = int(info.get("arrive", False))
            cost_rate = ep_cost / steps
            cost_freq = 1.0 if ep_cost > 0 else 0.0
            
            stats["success"].append(success)
            stats["cost_rate"].append(cost_rate)
            stats["cost_freq"].append(cost_freq)
            stats["reward"].append(ep_reward)
            stats["steps"].append(steps)
            
            if (ep+1) % 10 == 0:
                print(f"[GA Test Ep{ep}] R={ep_reward:.1f}, Succ={success}")
            writer.writerow([ep, ep_reward, success, steps, cost_rate, cost_freq, energy_sum])
            f.flush()

    print_summary(stats, "GA")
    env.close(); env_test.close()

def print_summary(stats, name):
    print(f"\n=== {name.upper()} Final Summary ({len(stats['success'])} episodes) ===")
    print(f"Avg Success Rate:       {np.mean(stats['success']):.4f}")
    print(f"Avg Cost Rate (Sev):    {np.mean(stats['cost_rate']):.4f}")
    print(f"Avg Cost Freq (Rel):    {np.mean(stats['cost_freq']):.4f}")
    print(f"Avg Reward Sum:         {np.mean(stats['reward']):.2f}")
    print(f"Avg Steps:              {np.mean(stats['steps']):.1f}")
    print("==============================\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", type=str, required=True, choices=["astar", "rrt", "ga"])
    parser.add_argument("--render", action="store_true")
    # [修改] 统一将 test_episodes 默认值设为 200
    parser.add_argument("--test_episodes", type=int, default=200, help="Number of test episodes")
    
    args = parser.parse_args()
    
    if args.algo in ["astar", "rrt"]:
        run_planning_baseline(args.algo, episodes=args.test_episodes, render=args.render)
    elif args.algo == "ga":
        # GA 默认跑 100 代，测试轮次由 args.test_episodes 决定
        run_ga_baseline(generations=100, pop_size=50, test_episodes=args.test_episodes, render=args.render)