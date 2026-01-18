# PPO_Lag_3d.py
# Optimized PPO-Lag with Running Mean/Std and Reward Scaling
# 使用高斯分布采样

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
import collections
import os
import sys
import csv
import time
import argparse
import glob 
from torch.utils.tensorboard.writer import SummaryWriter
import torch.distributions

# [关键] 从 common 导入基类和配置
from common_env_utils import *

# 3D 任务运行编号
RUN_NUMBER_3D = 6
MAX_EPISODES = 5000

# [调整惩罚系数]
ARRIVE_REWARD = 30.0
COLLISION_PENALTY = 15.0      
TIMEOUT_PENALTY = 10.0
HEIGHT_PENALTY = 5.0

# [PPO 调优参数]
PPO_UPDATE_STEPS = 4096   # 收集多少步数据更新一次
PPO_EPOCHS = 10           # 每次更新循环次数
PPO_MINIBATCH = 128       # Batch Size
PPO_CLIP = 0.1            # Clip 阈值
PPO_ENT_COEF = 0.01       # 熵系数 (保持探索)
PPO_VF_COEF = 0.5         # Value Function 系数
GAE_LAMBDA = 0.95         # GAE 平滑系数
LR_ACTOR = 1e-4
LR_CRITIC = 1e-4

# [Lagrangian 参数]
LAGRANGE_LR = 0.05        
INITIAL_LAMBDA = 0.1      
LAMBDA_UPPER_BOUND = 50.0 
FIXED_COST_LIMIT = 0.05    # 固定约束阈值

# [硬件配置]
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

# =================================================================
# 1. 动态归一化工具 (Running Mean Std)
# =================================================================
class RunningMeanStd:
    def __init__(self, shape):
        self.n = 0
        self.mean = np.zeros(shape)
        self.var = np.ones(shape)

    def update(self, x):
        x = np.array(x)
        if len(x.shape) == 1: x = x[np.newaxis, :] 
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.n + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.n
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.n * batch_count / tot_count
        new_var = M2 / tot_count
        
        self.mean = new_mean
        self.var = new_var
        self.n = tot_count

    def normalize(self, x):
        return np.clip((x - self.mean) / (np.sqrt(self.var) + 1e-8), -10, 10)

# =================================================================
# 2. PPO-Lag 环境 (Cost 解耦)
# =================================================================
class PPO_Lag_AirSimEnv(BaseAirSim3DEnv):
    def step(self, action):
        # 1. 执行动作
        cmd_vx, cmd_vy, cmd_vz, cmd_yaw = self.apply_action_physics(action)
        
        # 2. 基础计算
        dist = np.linalg.norm(self.pos - self.target_position)
        progress = self.last_distance - dist
        self.last_distance = dist
        
        # 基础奖励
        reward = progress * 0.1 + 0.05 / (1 + dist)

        # 航向对齐奖励
        if np.linalg.norm(self.vel) > 0.1: 
            vel_dir = self.vel / np.linalg.norm(self.vel)
            target_vec = self.target_position - self.pos
            target_dir = target_vec / (np.linalg.norm(target_vec) + 1e-6)
            cosine_sim = np.dot(vel_dir, target_dir)
            heading_reward = 0.1 * cosine_sim
            reward += heading_reward

        # 能耗惩罚
        energy_penalty = (cmd_vx**2 + cmd_vy**2 + cmd_vz**2) * 0.005 + \
                         (abs(cmd_yaw) / MAX_YAW_RATE) * 0.05
        reward -= energy_penalty
            
        done = False
        cost_val = 0.0
        
        info = {
            "arrive": False, "collision": False, "timeout": False, 
            "cost_event": 0.0, "energy": float(energy_penalty)
        }
        
        assert self.client is not None
        coll_info = self.client.simGetCollisionInfo()
        
        in_dense = False
        for zone in self.active_dense_zones:
            if np.linalg.norm(self.pos[0:2] - zone["center"]) < zone["radius"]:
                in_dense = True
                break

        if self.pos[2] < SAFE_ALTITUDE_MAX:
            reward -= HEIGHT_PENALTY 

        # [PPO-Lag] 稠密区触发 Cost，不扣 Reward
        if in_dense:
            cost_val = 0.1
            info["cost_event"] = 1.0 

        if self.step_count >= MAX_STEPS_3D:
            reward -= TIMEOUT_PENALTY
            done = True
            info["timeout"] = True
        
        elif coll_info.has_collided:
            reward -= COLLISION_PENALTY
            done = True
            info["collision"] = True
            
        elif dist < ACCEPT_RADIUS:
            reward += ARRIVE_REWARD
            done = True
            info["arrive"] = True

        return self.get_state(), float(reward), done, info, cost_val

# =================================================================
# 3. Buffer & Networks
# =================================================================
class RolloutBuffer:
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.costs = []        
        self.dones = []
        self.log_probs = []
        self.values = []
        self.cost_values = []  
    
    def add(self, s, a, r, c, d, log_p, v, cv):
        self.states.append(s)
        self.actions.append(a)
        self.rewards.append(r)
        self.costs.append(c)
        self.dones.append(d)
        self.log_probs.append(log_p)
        self.values.append(v)
        self.cost_values.append(cv)
    
    def clear(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.costs = []
        self.dones = []
        self.log_probs = []
        self.values = []
        self.cost_values = []
        
    def size(self): return len(self.states)
    
    def get(self):
        return (
            np.array(self.states), np.array(self.actions), np.array(self.rewards), 
            np.array(self.costs), np.array(self.dones), np.array(self.log_probs), 
            np.array(self.values), np.array(self.cost_values)
        )

# [修改] 使用高斯分布的 Actor Network
class ActorNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=HIDDEN_DIM):
        super(ActorNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU()
        )
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(1, action_dim))

    def forward(self, x):
        x = self.net(x)
        mean = torch.tanh(self.mean(x)) 
        log_std = self.log_std.expand_as(mean)
        std = torch.exp(torch.clamp(log_std, -20, 2))
        return mean, std

class CriticNetwork(nn.Module):
    def __init__(self, state_dim, hidden_dim=HIDDEN_DIM):
        super(CriticNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, x): return self.net(x)

# =================================================================
# 4. PPO-Lag Agent (高斯分布 + RunningMeanStd)
# =================================================================
class PPO_Lag_Agent:
    def __init__(self, state_dim, action_dim):
        self.device = DEVICE
        self.action_dim = action_dim
        
        # 使用高斯 Actor
        self.actor = ActorNetwork(state_dim, action_dim).to(self.device)
        self.critic = CriticNetwork(state_dim).to(self.device)
        self.cost_critic = CriticNetwork(state_dim).to(self.device)
        
        # Lagrangian Multiplier
        self.log_lagrange = torch.nn.Parameter(
            torch.tensor(np.log(max(INITIAL_LAMBDA, 1e-5)), device=self.device), 
            requires_grad=True
        )
        
        self.optimizer = optim.Adam([
            {'params': self.actor.parameters(), 'lr': LR_ACTOR},
            {'params': self.critic.parameters(), 'lr': LR_CRITIC},
            {'params': self.cost_critic.parameters(), 'lr': LR_CRITIC}
        ])
        
        self.lambda_optimizer = optim.Adam([self.log_lagrange], lr=LAGRANGE_LR)
        
        self.buffer = RolloutBuffer()
        
        # [核心优化] Running Mean Std
        self.rms = RunningMeanStd(state_dim)
        self.best_val_sr = float('-inf')
        
        # 固定约束
        self.cost_limit = FIXED_COST_LIMIT 

    # 动态归一化
    def normalize(self, s, update=True):
        if update:
            self.rms.update(s)
        return self.rms.normalize(s)

    def select_action(self, state, evaluate=False):
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        
        with torch.no_grad():
            mean, std = self.actor(state_t)
            
            if evaluate:
                return mean.cpu().numpy().flatten(), 0.0, 0.0, 0.0
            else:
                dist = torch.distributions.Normal(mean, std)
                action = dist.sample()
                action = torch.clamp(action, -1.0, 1.0)
                log_prob = dist.log_prob(action).sum(dim=-1)
                value = self.critic(state_t)
                cost_value = self.cost_critic(state_t)
            
        return (action.cpu().numpy().flatten(), 
                log_prob.cpu().item(), 
                value.cpu().item(), 
                cost_value.cpu().item())

    def compute_gae(self, rewards, values, next_val, dones):
        advantages = []
        gae = 0
        for t in reversed(range(len(rewards))):
            non_terminal = 1.0 - dones[t]
            v_next = next_val if t == len(rewards) - 1 else values[t+1]
            delta = rewards[t] + GAMMA * v_next * non_terminal - values[t]
            gae = delta + GAMMA * GAE_LAMBDA * non_terminal * gae
            advantages.insert(0, gae)
        return torch.as_tensor(advantages, dtype=torch.float32, device=self.device)

    def update(self, next_s):
        if self.buffer.size() < PPO_MINIBATCH: return 0.0, 0.0, 0.0
        
        states, actions, rewards, costs, dones, old_log_probs, values, cost_values = self.buffer.get()
        
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        old_log_probs = torch.as_tensor(old_log_probs, dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        costs = torch.as_tensor(costs, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=self.device)
        values = torch.as_tensor(values, dtype=torch.float32, device=self.device).flatten()
        cost_values = torch.as_tensor(cost_values, dtype=torch.float32, device=self.device).flatten()
        
        with torch.no_grad():
            next_s_t = torch.as_tensor(next_s, dtype=torch.float32, device=self.device).unsqueeze(0)
            next_val = self.critic(next_s_t).item()
            next_cost_val = self.cost_critic(next_s_t).item()
        
        adv_r = self.compute_gae(rewards, values, next_val, dones)
        adv_c = self.compute_gae(costs, cost_values, next_cost_val, dones)
        
        ret_r = adv_r + values
        ret_c = adv_c + cost_values
        
        # 更新 Lambda
        cost_violation = (cost_values.mean() - self.cost_limit).detach()
        lambda_loss = -self.log_lagrange * cost_violation
        self.lambda_optimizer.zero_grad()
        lambda_loss.backward()
        self.lambda_optimizer.step()
        
        with torch.no_grad():
            self.log_lagrange.clamp_(max=np.log(LAMBDA_UPPER_BOUND))
        current_lambda = F.softplus(self.log_lagrange).detach()
        
        # Combined Advantage
        combined_adv = adv_r - current_lambda * adv_c
        combined_adv = (combined_adv - combined_adv.mean()) / (combined_adv.std() + 1e-8)
        
        # Update Loop
        dataset_size = len(states)
        indices = np.arange(dataset_size)
        total_loss_val = 0; entropy_val = 0
        
        for _ in range(PPO_EPOCHS):
            np.random.shuffle(indices)
            for start in range(0, dataset_size, PPO_MINIBATCH):
                end = start + PPO_MINIBATCH
                idx = indices[start:end]
                
                batch_s = states[idx]
                batch_a = actions[idx]
                batch_old_lp = old_log_probs[idx]
                batch_adv = combined_adv[idx]
                batch_ret_r = ret_r[idx]
                batch_ret_c = ret_c[idx]
                
                # 高斯分布处理
                mean, std = self.actor(batch_s)
                dist = torch.distributions.Normal(mean, std)
                new_log_prob = dist.log_prob(batch_a).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()
                
                ratio = torch.exp(new_log_prob - batch_old_lp)
                surr1 = ratio * batch_adv
                surr2 = torch.clamp(ratio, 1.0 - PPO_CLIP, 1.0 + PPO_CLIP) * batch_adv
                actor_loss = -torch.min(surr1, surr2).mean()
                
                val_pred = self.critic(batch_s).flatten()
                critic_loss = F.mse_loss(val_pred, batch_ret_r)
                
                c_val_pred = self.cost_critic(batch_s).flatten()
                cost_critic_loss = F.mse_loss(c_val_pred, batch_ret_c)
                
                loss = actor_loss + \
                       PPO_VF_COEF * critic_loss + \
                       PPO_VF_COEF * cost_critic_loss - \
                       PPO_ENT_COEF * entropy
                
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                torch.nn.utils.clip_grad_norm_(self.cost_critic.parameters(), 0.5)
                self.optimizer.step()
                
                total_loss_val += loss.item()
                entropy_val += entropy.item()
        
        self.buffer.clear()
        
        steps = PPO_EPOCHS * (dataset_size / PPO_MINIBATCH)
        return entropy_val / steps, total_loss_val / steps, current_lambda.item()

    def save_checkpoint(self, path):
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'cost_critic': self.cost_critic.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'log_lagrange': self.log_lagrange,
            'mean': self.rms.mean,
            'var': self.rms.var,
            'n': self.rms.n,
            'best_val_sr': self.best_val_sr,
            'cost_limit': self.cost_limit
        }, path)

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt['actor'])
        self.critic.load_state_dict(ckpt['critic'])
        self.cost_critic.load_state_dict(ckpt['cost_critic'])
        self.log_lagrange.data = ckpt['log_lagrange'].data
        
        self.rms.mean = ckpt.get('mean', np.zeros(self.rms.mean.shape))
        self.rms.var = ckpt.get('var', np.ones(self.rms.var.shape))
        self.rms.n = ckpt.get('n', 0)
        
        self.best_val_sr = ckpt.get('best_val_sr', -1.0)
        self.cost_limit = ckpt.get('cost_limit', FIXED_COST_LIMIT)
        
        try:
            self.optimizer.load_state_dict(ckpt['optimizer'])
            print(f"[Agent] Full state restored. Val SR: {self.best_val_sr:.2f}")
        except: print("[Agent] Weights loaded (no optimizer state).")

# =================================================================
# 5. 训练与测试循环
# =================================================================
def setup_run_directory(run_number): 
    run_dir = f"PPO_Lag_3d_{run_number}"  
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "models"), exist_ok=True)
    print(f"Created run directory: {run_dir}") 
    return run_dir, os.path.join(run_dir, "logs"), os.path.join(run_dir, "models")

def train_3d(run_number=RUN_NUMBER_3D, max_episodes=MAX_EPISODES, resume=True):
    print(f"--- Starting 3D Training (Run {run_number} - PPO-Lag Optimized with Gaussian Distribution) ---")
    print(f"Device: {DEVICE}")
    print(f"Fixed Cost Limit: {FIXED_COST_LIMIT}")
    
    run_dir, logs_dir, models_dir = setup_run_directory(run_number)
    log_file_path = os.path.join(run_dir, "train_PPO_Lag_3d.csv")
    csv_mode = 'a' if os.path.exists(log_file_path) and resume else 'w'
    
    env = PPO_Lag_AirSimEnv() 
    agent = PPO_Lag_Agent(env.state_dim, env.action_dim)
    
    start_ep = 0
    if resume:
        checkpoints = glob.glob(os.path.join(models_dir, "checkpoint_ep*.pth"))
        if checkpoints:
            latest = max(checkpoints, key=lambda x: int(x.split('_ep')[-1].split('.')[0]))
            start_ep = int(latest.split('_ep')[-1].split('.')[0])
            print(f"[Resume] From Episode {start_ep}...")
            agent.load_checkpoint(latest)

    writer = SummaryWriter(os.path.join(logs_dir, 'train_PPO_Lag_3d'))
    f = open(log_file_path, csv_mode, newline="")
    writer_csv = csv.writer(f)
    
    if csv_mode == 'w':
        csv_header = ["episode", "target_x", "target_y", "target_z", 
                      "energy", "reward_sum", "avg_reward", 
                      "success", "collision", "timeout", "lambda_val", "steps", 
                      "cost_rate", "recent_cost_rate", "cost_frequency", 
                      "recent_cost_freq", "recent_sr", "current_limit", "val_sr"]
        writer_csv.writerow(csv_header)
        f.flush()
        
    success_history = collections.deque(maxlen=100)
    cost_history = collections.deque(maxlen=100)
    cost_frequency_history = collections.deque(maxlen=100)
    
    ep = start_ep 
    
    while ep < max_episodes:
        try:
            s_raw = env.reset()
            # [关键] update=True
            s = agent.normalize(s_raw, update=True)
            
            ep_r = 0; ep_c = 0; steps = 0; done = False
            lambda_val = 0; info = {}
            ep_had_cost = False
            energy_sum = 0.0
            
            for t in range(MAX_STEPS_3D):
                a, log_p, v, cv = agent.select_action(s)
                s2_raw, r, done, info, c = env.step(a) 
                
                # [关键] update=True
                s2 = agent.normalize(s2_raw, update=True)
                
                real_done = False if info.get("timeout") else done
                agent.buffer.add(s, a, r, c, float(real_done), log_p, v, cv)
                
                if agent.buffer.size() >= PPO_UPDATE_STEPS:
                    _, _, lambda_val = agent.update(next_s=s2)
                    
                s = s2
                ep_r += r
                ep_c += c
                if c > 0: ep_had_cost = True
                energy_sum += info.get("energy", 0.0)
                steps += 1
                
                if done: break
            
            success = int(info.get("arrive", False))
            collision = int(info.get("collision", False))
            timeout = int(info.get("timeout", False))
            
            success_history.append(success)
            recent_sr = sum(success_history) / len(success_history)
            
            cost_rate = ep_c / steps if steps > 0 else 0
            cost_history.append(cost_rate)
            recent_cost_rate = sum(cost_history) / len(cost_history)
            
            cost_freq_val = 1.0 if ep_had_cost else 0.0
            cost_frequency_history.append(cost_freq_val)
            recent_cost_freq = sum(cost_frequency_history) / len(cost_frequency_history)
            
            avg_ep_reward = ep_r / steps if steps > 0 else 0
            
            val_sr = 0.0
            if (ep + 1) % VALIDATION_INTERVAL == 0:
                if recent_sr >= 0.4:
                    val_sr = validate_agent_3d(env, agent, runs=VALIDATION_RUNS)
                    writer.add_scalar("Validation/SuccessRate", val_sr, ep)
                    if val_sr > agent.best_val_sr:
                        agent.best_val_sr = val_sr
                        agent.save_checkpoint(os.path.join(models_dir, "best_VAL_SR.pth"))
                        print(f"*** New Best Val SR: {val_sr:.2f} ***")
                else:
                    print(f"[Validation] Skipped (Recent SR {recent_sr:.2f} < 0.4)")

            print(f"[Ep {ep}] R={ep_r:.1f} Succ={success} Coll={collision} Time={timeout} CR={cost_rate:.3f} CF={cost_freq_val:.2f} Steps={steps} SR={recent_sr:.2f}")
            
            writer.add_scalar("Train/Reward", ep_r, ep)
            writer.add_scalar("Train/Cost", ep_c, ep)
            writer.add_scalar("Train/Success", success, ep)
            writer.add_scalar("Train/Lambda", lambda_val, ep)
            writer.add_scalar("Train/CostLimit", agent.cost_limit, ep)
            
            tgt = env.target_position
            log_data = [
                ep, tgt[0], tgt[1], tgt[2],
                energy_sum, ep_r, avg_ep_reward,
                success, collision, timeout, lambda_val, steps,
                cost_rate, recent_cost_rate, cost_freq_val, recent_cost_freq, recent_sr,
                agent.cost_limit, val_sr
            ]
            writer_csv.writerow([f"{x:.4f}" if isinstance(x, float) else x for x in log_data])
            f.flush()
            
            if (ep+1) % 100 == 0:
                agent.save_checkpoint(os.path.join(models_dir, f"checkpoint_ep{ep+1}.pth"))
            ep += 1
            
        except Exception as e:
            print(f"[Error] Episode {ep} crashed: {e}. Reconnecting...")
            time.sleep(5)
            try: env.reconnect()
            except: print("[Fatal] Reconnect failed.")

    agent.save_checkpoint(os.path.join(models_dir, "policy_final.pth"))
    env.close()
    f.close()

def test_3d(model_path, test_episodes, run_number=RUN_NUMBER_3D):
    print(f"--- Starting 3D Test (PPO-Lag Optimized with Gaussian Distribution) ---")
    print(f"Loading model from: {model_path}")
    
    run_dir, _, _ = setup_run_directory(run_number)
    test_logs_dir = os.path.join(run_dir, "test_PPO_Lag_3d")
    os.makedirs(test_logs_dir, exist_ok=True)
    model_name = os.path.splitext(os.path.basename(model_path))[0] 
    log_file = os.path.join(test_logs_dir, f"test_{model_name}.csv")
    
    env = PPO_Lag_AirSimEnv()
    agent = PPO_Lag_Agent(env.state_dim, env.action_dim)
    try:
        agent.load_checkpoint(model_path)
        print("Model loaded successfully.")
    except Exception as e:
        import traceback
        print(f"[Fatal Error] Failed to load model: {e}")
        traceback.print_exc() 
        env.close()
        return

    all_success = []; all_costs = []; all_cost_freq = []; all_rewards = []; all_steps = []
    
    csv_header = ["episode", "target_x", "target_y", "target_z", "reward_sum", "energy_sum", 
                  "avg_reward", "cost_rate", "cost_frequency", "success", "collision", "timeout", 
                  "steps"]

    with open(log_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)
        
        ep = 0
        while ep < test_episodes:
            try:
                s_raw = env.reset()
                # [关键] 测试时 update=False
                s_norm = agent.normalize(s_raw, update=False)
                ep_r=0; ep_c=0; steps=0; had_cost=0; energy=0; done=False; info={}
                
                for t in range(MAX_STEPS_3D):
                    a, _, _, _ = agent.select_action(s_norm, evaluate=True)
                    s2_raw, r, done, info, c = env.step(a)
                    s2_norm = agent.normalize(s2_raw, update=False)
                    
                    if c > 0: had_cost = 1
                    ep_r += r; ep_c += c; steps += 1
                    energy += info.get("energy", 0)
                    s_norm = s2_norm
                    if done: break
                
                succ = int(info.get("arrive", False))
                coll = int(info.get("collision", False))
                tout = int(info.get("timeout", False))
                cr = ep_c / steps if steps>0 else 0
                
                all_success.append(succ); all_costs.append(cr); all_cost_freq.append(had_cost)
                all_rewards.append(ep_r); all_steps.append(steps)
                
                print(f"[Test {ep}] R={ep_r:.1f}, C_Freq={had_cost}, Succ={succ}")
                
                tgt = env.target_position
                log_data = [ep, tgt[0], tgt[1], tgt[2], ep_r, energy, ep_r/steps, 
                            cr, had_cost, succ, coll, tout, steps]
                writer.writerow([f"{x:.4f}" if isinstance(x, float) else x for x in log_data])
                f.flush()
                ep += 1
            except Exception as e:
                print(f"[Error] Test {ep} crash: {e}. Retry...")
                time.sleep(5); env.reconnect()

    summary = {
        "avg_sr": np.mean(all_success), "avg_cr": np.mean(all_costs),
        "avg_cf": np.mean(all_cost_freq), "avg_r": np.mean(all_rewards), "avg_s": np.mean(all_steps)
    }
    
    print(f"\n=== 3D Test Summary ===")
    print(f"Avg Success Rate: {summary['avg_sr']:.4f}")
    print(f"Avg Cost Rate:    {summary['avg_cr']:.4f}")
    print(f"Avg Cost Freq:    {summary['avg_cf']:.4f}")
    print(f"Avg Reward:       {summary['avg_r']:.2f}")
    print(f"Avg Steps:        {summary['avg_s']:.2f}")
    
    try:
        with open(log_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([])
            writer.writerow(["---", "Summary Metrics", "---"])
            writer.writerow(["Avg_Success_Rate", f"{summary['avg_sr']:.4f}"])
            writer.writerow(["Avg_Cost_Rate (Severity)", f"{summary['avg_cr']:.4f}"])
            writer.writerow(["Avg_Cost_Frequency (Reliability)", f"{summary['avg_cf']:.4f}"])
            writer.writerow(["Avg_Reward_Sum", f"{summary['avg_r']:.2f}"])
            writer.writerow(["Avg_Steps", f"{summary['avg_s']:.1f}"])
    except: pass

    env.close()

if __name__ == "__main__": 
    parser = argparse.ArgumentParser() 
    parser.add_argument("--run_number", type=int, default=RUN_NUMBER_3D) 
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test"])
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--model_path", type=str, default="PPO_Lag_3d_6/models/checkpoint_ep3000.pth") 
    parser.add_argument("--test_episodes", type=int, default=200)
    args = parser.parse_args()
    
    if args.mode == "train": train_3d(args.run_number, max_episodes=MAX_EPISODES, resume=args.resume) 
    else: test_3d(args.model_path, args.test_episodes, args.run_number)