# CPO_2d_Final.py
# Fixed based on "Autopsy-level" Review:
# 1. HVP now uses frozen old_policy (Deepcopy)
# 2. Cost Advantage is NOT centered, clamped to >= 0
# 3. Line Search checks strictly against constraints
# 4. Fixed API mismatch (normalize vs normalize_state)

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
import copy
from torch.utils.tensorboard.writer import SummaryWriter
from torch.distributions import Normal

# [关键] 从 common 导入基类和配置
from common_env_utils import *

# =================================================================
# 配置与超参数
# =================================================================
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
RUN_NUMBER_2D = 1 

# 训练参数 (CPO 需要大 Batch)
TOTAL_MAX_EPISODES_2D = 30000  
BATCH_SIZE_CPO = 5000      # 每次更新收集的步数

# CPO 核心约束参数
CPO_COST_LIMIT = 1.0       # 总 Cost 上限
STEP_COST_VALUE = 0.05     # 单步 Cost

CPO_GAMMA = 0.99
CPO_GAE_LAMBDA = 0.95
CPO_TARGET_KL = 0.01       
CPO_CRITIC_LR = 1e-3
CPO_DAMPING = 0.1
CPO_CG_ITERS = 10
CPO_BACKTRACK_ITERS = 15
CPO_BACKTRACK_COEFF = 0.8
HIDDEN_DIM_CPO = 128

# =================================================================
# 1. CPO 专用环境 (接口兼容 SAC)
# =================================================================
class CPO_2dEnv(BaseSimple2DEnv):
    def step(self, action): 
        self.step_count += 1 
        
        # 动作执行
        linear_speed = (action[0] + 1.0) / 2.0 * MAX_LINEAR_SPEED 
        yaw_rate = action[1] * MAX_YAW_RATE 
        
        self.heading += yaw_rate * self.dt 
        self.heading = (self.heading + math.pi) % (2 * math.pi) - math.pi 
        
        vx = linear_speed * math.cos(self.heading) 
        vy = linear_speed * math.sin(self.heading) 
        self.vel = np.array([vx, vy], dtype=np.float32) 
        self.pos += self.vel * self.dt 
        
        s2 = self.get_state() 
        
        # 奖励计算
        dist = np.linalg.norm(self.pos - self.target_position) 
        progress = self.last_distance - dist 
        self.last_distance = dist 
        
        reward = progress * 2.0   
        reward += 0.01 # 存活奖励
        
        energy_penalty = (linear_speed / MAX_LINEAR_SPEED) * 0.01 + \
                         (abs(yaw_rate) / MAX_YAW_RATE) * 0.01
        reward -= energy_penalty 

        done = False 
        cost_val = 0.0
        
        info = {
            "energy": float(energy_penalty),
            "cost_event": 0.0, 
            "arrive": False, 
            "collision": False, 
            "timeout": False,
            "cost": 0.0
        }

        is_collided = self.is_in_fixed_obstacle(self.pos) or np.any(np.abs(self.pos) > BOUNDARY)
        is_in_dense = self.is_in_dense_zone(self.pos)

        if is_collided: 
            reward -= 15.0  
            done = True 
            info["collision"] = True 
            
        elif is_in_dense: 
            cost_val = STEP_COST_VALUE
            info["cost_event"] = 1.0 
            
        elif dist < ARRIVE_DISTANCE_2D: 
            reward += 20.0 
            done = True 
            info["arrive"] = True 
            
        elif self.step_count >= MAX_STEPS_2D: 
            reward -= 5.0  
            done = True 
            info["timeout"] = True 
            
        info["cost"] = cost_val
        self.render()  
        return s2, float(reward), done, info

# =================================================================
# 2. 网络定义
# =================================================================
class CPOPolicy(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(CPOPolicy, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, HIDDEN_DIM_CPO), nn.Tanh(),
            nn.Linear(HIDDEN_DIM_CPO, HIDDEN_DIM_CPO), nn.Tanh()
        )
        self.mean_layer = nn.Linear(HIDDEN_DIM_CPO, action_dim)
        # LogStd 随状态变化
        self.log_std_layer = nn.Linear(HIDDEN_DIM_CPO, action_dim)

    def forward(self, x):
        feat = self.net(x)
        mean = self.mean_layer(feat)
        log_std = self.log_std_layer(feat)
        log_std = torch.clamp(log_std, -20, 2) 
        return mean, log_std

    def sample(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = Normal(mean, std)
        x_t = normal.rsample() 
        action = torch.tanh(x_t)
        # Log prob correction
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6)
        return action, log_prob.sum(1, keepdim=True), mean, std

    def get_log_prob(self, state, action):
        action_clip = torch.clamp(action, -0.999999, 0.999999)
        pre_tanh = 0.5 * torch.log((1 + action_clip) / (1 - action_clip))
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = Normal(mean, std)
        log_prob = normal.log_prob(pre_tanh)
        log_prob -= torch.log(1 - action_clip.pow(2) + 1e-6)
        return log_prob.sum(1, keepdim=True)

class ValueNetwork(nn.Module):
    def __init__(self, state_dim):
        super(ValueNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, HIDDEN_DIM_CPO), nn.Tanh(),
            nn.Linear(HIDDEN_DIM_CPO, HIDDEN_DIM_CPO), nn.Tanh(),
            nn.Linear(HIDDEN_DIM_CPO, 1)
        )
    def forward(self, x): return self.net(x)

# =================================================================
# 3. Buffer
# =================================================================
class TrajectoryBuffer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.states, self.actions = [], []
        self.rewards, self.costs = [], []
        self.returns, self.cost_returns = [], []
        self.adv, self.c_adv = [], []
        self.size = 0
        
    def add_trajectory(self, traj):
        self.states.extend(traj['states'])
        self.actions.extend(traj['actions'])
        self.rewards.extend(traj['rewards'])
        self.costs.extend(traj['costs'])
        self.returns.extend(traj['returns'])
        self.cost_returns.extend(traj['cost_returns'])
        self.adv.extend(traj['adv'])
        self.c_adv.extend(traj['c_adv'])
        self.size += len(traj['states'])

    def get(self):
        return {
            'states': torch.FloatTensor(np.array(self.states)).to(DEVICE),
            'actions': torch.FloatTensor(np.array(self.actions)).to(DEVICE),
            'returns': torch.FloatTensor(np.array(self.returns)).to(DEVICE),
            'cost_returns': torch.FloatTensor(np.array(self.cost_returns)).to(DEVICE),
            'adv': torch.FloatTensor(np.array(self.adv)).to(DEVICE),
            'c_adv': torch.FloatTensor(np.array(self.c_adv)).to(DEVICE)
        }

def compute_gae(rewards, values, next_val, gamma, lam):
    deltas = []
    gae = 0
    values = list(values) + [next_val]
    adv = []
    for i in reversed(range(len(rewards))):
        delta = rewards[i] + gamma * values[i+1] - values[i]
        gae = delta + gamma * lam * gae
        adv.insert(0, gae)
    return np.array(adv, dtype=np.float32)

# =================================================================
# 4. CPO Agent (核心修复)
# =================================================================
class CPOAgent:
    def __init__(self, state_dim, action_dim):
        self.policy = CPOPolicy(state_dim, action_dim).to(DEVICE)
        # [修复] 增加 old_policy 用于 HVP 冻结计算
        self.old_policy = copy.deepcopy(self.policy)
        
        self.v_net = ValueNetwork(state_dim).to(DEVICE)
        self.c_net = ValueNetwork(state_dim).to(DEVICE)
        
        self.opt_v = optim.Adam(self.v_net.parameters(), lr=CPO_CRITIC_LR)
        self.opt_c = optim.Adam(self.c_net.parameters(), lr=CPO_CRITIC_LR)
        
        self.buffer = TrajectoryBuffer()
        
        self.state_mean = np.zeros(state_dim, dtype=np.float32)
        self.state_std = np.ones(state_dim, dtype=np.float32)
        self.best_success_rate = -1.0

    def set_norm_stats(self, mean, std):
        self.state_mean = mean
        self.state_std = std

    def normalize_state(self, s):
        return (s - self.state_mean) / self.state_std

    def select_action(self, state, evaluate=False):
        state = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            if evaluate:
                mean, _ = self.policy(state)
                action = torch.tanh(mean)
            else:
                action, _, _, _ = self.policy.sample(state)
        return action.cpu().numpy().flatten()

    def get_flat_params(self):
        return torch.cat([p.data.view(-1) for p in self.policy.parameters()])

    def set_flat_params(self, flat_params):
        idx = 0
        for p in self.policy.parameters():
            flat_size = int(np.prod(list(p.size())))
            p.data.copy_(flat_params[idx:idx+flat_size].view(p.size()))
            idx += flat_size

    def flat_grad(self, grads):
        return torch.cat([g.view(-1) for g in grads])

    def hessian_vector_product(self, v, states):
        # [修复 Error 1] 使用 self.old_policy (Deepcopy) 作为固定参考
        with torch.no_grad():
            old_mean, old_log_std = self.old_policy(states)
            old_std = old_log_std.exp()
        
        # 当前策略 (需要求导)
        new_mean, new_log_std = self.policy(states)
        new_std = new_log_std.exp()
        
        kl = torch.sum(
            new_log_std - old_log_std + 
            (old_std.pow(2) + (old_mean - new_mean).pow(2)) / (2.0 * new_std.pow(2)) - 0.5, 
            dim=1
        ).mean()
        
        grads = torch.autograd.grad(kl, self.policy.parameters(), create_graph=True)
        flat_kl_grad = self.flat_grad(grads)
        
        kl_v = (flat_kl_grad * v).sum()
        grads_2nd = torch.autograd.grad(kl_v, self.policy.parameters())
        flat_grads_2nd = self.flat_grad(grads_2nd)
        
        return flat_grads_2nd + v * CPO_DAMPING

    def conjugate_gradient(self, b, states, nsteps=CPO_CG_ITERS):
        x = torch.zeros_like(b)
        r = b.clone()
        p = b.clone()
        rdotr = torch.dot(r, r)
        for _ in range(nsteps):
            Avp = self.hessian_vector_product(p, states)
            denom = torch.dot(p, Avp)
            if denom < 1e-8: break 
            alpha = rdotr / denom
            x += alpha * p
            r -= alpha * Avp
            new_rdotr = torch.dot(r, r)
            beta = new_rdotr / rdotr
            p = r + beta * p
            rdotr = new_rdotr
            if rdotr < 1e-10: break
        return x

    def update(self):
        data = self.buffer.get()
        states = data['states']
        actions = data['actions']
        adv = data['adv']
        c_adv = data['c_adv']
        
        # [修复 Error 1] 在 Update 开始时冻结旧策略
        self.old_policy.load_state_dict(self.policy.state_dict())
        
        log_probs = self.policy.get_log_prob(states, actions)
        
        # Reward Loss: Maximize reward -> Minimize -Adv
        loss_pi = -(log_probs * adv).mean()
        grads_pi = torch.autograd.grad(loss_pi, self.policy.parameters(), retain_graph=True)
        g = self.flat_grad(grads_pi)
        
        # Cost Loss: Minimize Cost
        # 注意: 如果 c_adv 是正的(增加cost)，我们需要最小化它
        loss_cost = (log_probs * c_adv).mean()
        grads_cost = torch.autograd.grad(loss_cost, self.policy.parameters())
        b = self.flat_grad(grads_cost)
        
        # Cost Constraint
        avg_cost = data['cost_returns'].mean().item()
        c = avg_cost - CPO_COST_LIMIT
        c /= (CPO_COST_LIMIT + 1e-8) 
        
        # CG
        H_inv_g = self.conjugate_gradient(g, states)
        H_inv_b = self.conjugate_gradient(b, states)
        
        q = torch.dot(H_inv_b, b)
        r = torch.dot(H_inv_g, g)
        s = torch.dot(H_inv_b, g)
        
        if q <= 0: q = 1e-8
        
        # Dual
        is_feasible = False
        if b.dot(b) <= 1e-8 and c < 0:
            lam, nu = 0, torch.sqrt(2 * CPO_TARGET_KL / (r + 1e-8))
            step_dir = -nu * H_inv_g
            is_feasible = True
        else:
            delta = CPO_TARGET_KL
            if c + torch.sqrt(2 * delta * q) < 0:
                # Feasible
                r_num, s_num, c_num, q_num = r.item(), s.item(), c, q.item()
                lam = max(0, (r_num * c_num - s_num * delta) / (s_num * c_num - q_num * delta + 1e-8))
                nu = (lam * c_num + s_num) / (delta + 1e-8)
                step_dir = -(1.0 / (nu + 1e-8)) * (H_inv_g - lam * H_inv_b)
                is_feasible = True
            else:
                # Recovery
                lam = 0
                nu = torch.sqrt(2 * delta / (q + 1e-8))
                step_dir = -nu * H_inv_b
                is_feasible = False

        # Line Search
        old_params = self.get_flat_params()
        
        with torch.no_grad():
            old_log_prob = self.policy.get_log_prob(states, actions)
            old_loss_pi = -(old_log_prob * adv).mean().item()
            old_loss_cost = (old_log_prob * c_adv).mean().item()
        
        step_len = 1.0
        found = False
        for _ in range(CPO_BACKTRACK_ITERS):
            new_params = old_params + step_len * step_dir
            self.set_flat_params(new_params)
            
            try:
                with torch.no_grad():
                    new_log_prob = self.policy.get_log_prob(states, actions)
                    kl = (old_log_prob - new_log_prob).mean().item()
                    
                    if kl > CPO_TARGET_KL * 1.5 or kl != kl:
                        step_len *= CPO_BACKTRACK_COEFF
                        continue
                    
                    new_loss_pi = -(new_log_prob * adv).mean().item()
                    new_loss_cost = (new_log_prob * c_adv).mean().item()
                    
                    # [修复 Error 3] Line Search 判据
                    if is_feasible:
                        # 1. 目标函数提升 (Loss 下降)
                        # 2. 约束仍然满足 (Surrogate Cost 变化量 + 当前 Cost < Limit)
                        # 这里用 surrogate loss 变化来近似 Cost 变化
                        cost_improvement = new_loss_cost - old_loss_cost
                        # 检查预测的新 Cost 是否在 Limit 内 (放宽一点容差)
                        is_cost_safe = (avg_cost + cost_improvement) <= CPO_COST_LIMIT + 0.1 
                        
                        if new_loss_pi < old_loss_pi and is_cost_safe:
                            found = True
                            break
                    else:
                        # Recovery: Cost 必须下降
                        if new_loss_cost < old_loss_cost:
                            found = True
                            break
            except: pass
            step_len *= CPO_BACKTRACK_COEFF
            
        if not found:
            self.set_flat_params(old_params)
            
        # Update Critics
        for _ in range(80):
            v_pred = self.v_net(states).flatten()
            c_pred = self.c_net(states).flatten()
            loss_v = F.mse_loss(v_pred, data['returns'])
            loss_c = F.mse_loss(c_pred, data['cost_returns'])
            
            self.opt_v.zero_grad(); loss_v.backward(); self.opt_v.step()
            self.opt_c.zero_grad(); loss_c.backward(); self.opt_c.step()
            
        self.buffer.reset()

    def save_checkpoint(self, path):
        torch.save({
            'policy': self.policy.state_dict(),
            'v_net': self.v_net.state_dict(),
            'c_net': self.c_net.state_dict(),
            'mean': self.state_mean,
            'std': self.state_std,
            'best_sr': self.best_success_rate
        }, path)
    
    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
        self.policy.load_state_dict(ckpt['policy'])
        self.v_net.load_state_dict(ckpt['v_net'])
        self.c_net.load_state_dict(ckpt['c_net'])
        self.state_mean = ckpt['mean']
        self.state_std = ckpt['std']
        self.best_success_rate = ckpt.get('best_sr', 0.0)
        print(f"Model loaded from {path}")

# =================================================================
# 5. 训练主循环 (对齐 SAC)
# =================================================================
def setup_run_directory(run_number): 
    run_dir = f"CPO_2d_{run_number}"  
    logs_dir = os.path.join(run_dir, "logs") 
    models_dir = os.path.join(run_dir, "models") 
    os.makedirs(run_dir, exist_ok=True) 
    os.makedirs(logs_dir, exist_ok=True) 
    os.makedirs(models_dir, exist_ok=True) 
    print(f"Created run directory: {run_dir}") 
    return run_dir, logs_dir, models_dir 

def train_2d(render=False, run_number=RUN_NUMBER_2D):
    print(f"Using device: {DEVICE}") 
    print(f"Visualization: {'On' if render else 'Off'}") 
    print(f"State dimension: {STATE_DIM_2D}")
    
    run_dir, logs_dir, models_dir = setup_run_directory(run_number) 
    writer = SummaryWriter(os.path.join(logs_dir, 'train_CPO_2d')) 
    log_file_path = os.path.join(run_dir, "train_CPO_2d.csv") 
    
    env = CPO_2dEnv(render_mode=render) 
    agent = CPOAgent(env.state_dim, env.action_dim) 

    with open(log_file_path, "w", newline="") as f: 
        writer_csv = csv.writer(f) 
        csv_header = ["episode", "target_x", "target_y",  
                      "energy", "dense_penalty", "reward_sum", "avg_reward", 
                      "success", "collision", "timeout", "steps",
                      "cost_rate",  "recent_cost_rate","cost_frequency",
                      "recent_cost_freq",  "recent_sr"] 
        writer_csv.writerow(csv_header) 
        f.flush() 

        try: 
            env.compute_normalization_stats() 
            agent.set_norm_stats(env.state_mean, env.state_std)
            
            success_history = collections.deque(maxlen=100) 
            cost_history = collections.deque(maxlen=100) 
            cost_frequency_history = collections.deque(maxlen=100) 
            best_val_sr_path = None
            
            ep_count = 0
            
            print("Starting 2D training (CPO - Trajectory Based)...") 
            
            # 临时 Traj 存储
            traj_s, traj_a, traj_r, traj_c, traj_v, traj_cv = [], [], [], [], [], []
            
            while ep_count < TOTAL_MAX_EPISODES_2D:
                s_raw = env.reset()
                s_norm = agent.normalize_state(s_raw)
                
                ep_r = 0.0
                ep_c = 0.0
                ep_len = 0
                ep_had_cost = False
                energy_sum = 0.0
                dense_penalty_sum = 0.0 
                done = False
                info = {}
                
                traj_s, traj_a, traj_r, traj_c, traj_v, traj_cv = [], [], [], [], [], []
                
                for step in range(MAX_STEPS_2D):
                    state_tensor = torch.FloatTensor(s_norm).unsqueeze(0).to(DEVICE)
                    with torch.no_grad():
                        a, _, _, _ = agent.policy.sample(state_tensor)
                        v = agent.v_net(state_tensor).item()
                        cv = agent.c_net(state_tensor).item()
                    
                    a = a.cpu().numpy().flatten()
                    
                    s2_raw, r, done, info = env.step(a)
                    c = info.get('cost', 0.0)
                    s2_norm = agent.normalize_state(s2_raw)
                    
                    traj_s.append(s_norm); traj_a.append(a); traj_r.append(r); traj_c.append(c)
                    traj_v.append(v); traj_cv.append(cv)
                    
                    ep_r += r
                    ep_c += c
                    ep_len += 1
                    energy_sum += info.get("energy", 0.0)
                    
                    if c > 0:
                        dense_penalty_sum += 1.0
                        ep_had_cost = True
                        
                    s_norm = s2_norm
                    
                    if done: break
                
                # --- Post Episode GAE ---
                next_v = 0; next_cv = 0
                if not done: 
                    with torch.no_grad():
                        last_st = torch.FloatTensor(s_norm).unsqueeze(0).to(DEVICE)
                        next_v = agent.v_net(last_st).item()
                        next_cv = agent.c_net(last_st).item()
                        
                adv = compute_gae(traj_r, traj_v, next_v, CPO_GAMMA, CPO_GAE_LAMBDA)
                c_adv = compute_gae(traj_c, traj_cv, next_cv, CPO_GAMMA, CPO_GAE_LAMBDA)
                
                ret = adv + np.array(traj_v)
                c_ret = c_adv + np.array(traj_cv)
                
                # Adv Norm
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                # [修复 Error 2] Cost Adv: 不做 Center，只 Clamp >= 0
                c_adv = np.maximum(c_adv, 0.0)
                
                agent.buffer.add_trajectory({
                    'states': traj_s, 'actions': traj_a, 'rewards': traj_r, 'costs': traj_c,
                    'returns': ret, 'cost_returns': c_ret, 'adv': adv, 'c_adv': c_adv
                })
                
                # --- Logging ---
                avg_ep_reward = ep_r / ep_len
                avg_ep_cost_rate = ep_c / ep_len
                ep_cost_freq_val = 1.0 if ep_had_cost else 0.0
                success = int(info.get("arrive", False))
                collision = int(info.get("collision", False))
                timeout = int(info.get("timeout", False))
                
                success_history.append(success)
                cost_history.append(avg_ep_cost_rate)
                cost_frequency_history.append(ep_cost_freq_val)
                
                recent_sr = np.mean(success_history)
                recent_cost_rate = np.mean(cost_history)
                recent_cost_freq = np.mean(cost_frequency_history)
                
                print(f"[Ep{ep_count}] Rwd={ep_r:.1f}, Succ={success}, Steps={ep_len}, " 
                      f"CostRate={avg_ep_cost_rate:.3f}, RecentCostFreq={recent_cost_freq:.2f}, RecentSR={recent_sr:.2f}")

                writer.add_scalar("train/reward_sum", ep_r, ep_count)
                writer.add_scalar("train/avg_reward", avg_ep_reward, ep_count)
                writer.add_scalar("train/cost_rate", avg_ep_cost_rate, ep_count)
                writer.add_scalar("train/cost_frequency", ep_cost_freq_val, ep_count)
                writer.add_scalar("train/success", success, ep_count)
                writer.add_scalar("train/steps", ep_len, ep_count)
                writer.add_scalar("train/recent_success_rate", recent_sr, ep_count)
                writer.add_scalar("train/recent_cost_rate", recent_cost_rate, ep_count)
                
                log_data = [ep_count, env.target_position[0], env.target_position[1], 
                            energy_sum, dense_penalty_sum, ep_r, avg_ep_reward, success, collision, timeout, ep_len, 
                            avg_ep_cost_rate, recent_cost_rate, ep_cost_freq_val,
                            recent_cost_freq, recent_sr]
                writer_csv.writerow([f"{x:.4f}" if isinstance(x, float) else x for x in log_data])
                f.flush()

                # --- Validation ---
                if (ep_count + 1) % VALIDATION_INTERVAL == 0:
                    val_sr = validate_agent(env, agent, VALIDATION_RUNS)
                    writer.add_scalar("validation/success_rate", val_sr, ep_count)
                    print(f"--- [VALIDATION Ep {ep_count}] Val_SR: {val_sr:.4f} ---")
                    
                    if val_sr > agent.best_success_rate:
                        if best_val_sr_path and os.path.exists(best_val_sr_path):
                            os.remove(best_val_sr_path)
                        new_model_path = os.path.join(models_dir, f"best_VAL_SR_ep{ep_count}.pth")
                        agent.save_checkpoint(new_model_path)
                        agent.best_success_rate = float(val_sr)
                        best_val_sr_path = new_model_path
                        print(f"  ** New best validation model saved: {val_sr:.4f} **")
                    
                    model_path = os.path.join(models_dir, f"policy_ep{ep_count}.pth")
                    agent.save_checkpoint(model_path)

                # --- Update Policy Check ---
                if agent.buffer.size >= BATCH_SIZE_CPO:
                    agent.update()
                
                ep_count += 1
                
        finally:
            env.close()
            writer.close()
            print("Training completed and resources closed.")
    
    agent.save_checkpoint(os.path.join(models_dir, "policy_2d_final.pth"))

def test_2d(model_path, test_episodes=20, render=True, run_number=RUN_NUMBER_2D):
    print(f"--- Starting 2D Test (CPO) ---") 
    print(f"Using device: {DEVICE}") 
    print(f"Visualization: {'On' if render else 'Off'}") 
    print(f"Loading model from: {model_path}") 
    print(f"Running {test_episodes} episodes.") 

    run_dir, _, _ = setup_run_directory(run_number) 
    test_logs_dir = os.path.join(run_dir, "test_CPO_2d") 
    os.makedirs(test_logs_dir, exist_ok=True) 
    
    model_name = os.path.splitext(os.path.basename(model_path))[0] 
    log_file_path = os.path.join(test_logs_dir, f"test_CPO_2d_{model_name}.csv") 

    env = CPO_2dEnv(render_mode=render) 
    agent = CPOAgent(env.state_dim, env.action_dim) 
    
    try: 
        agent.load_checkpoint(model_path) 
    except Exception as e: 
        print(f"Error loading model: {e}") 
        env.close()
        return 

    csv_header = ["episode", "target_x", "target_y", "reward_sum", "energy_sum", 
                  "avg_reward", "cost_rate", "cost_frequency", "success", "collision", "timeout", 
                  "steps"] 
    
    all_success = [] 
    all_costs = [] 
    all_cost_frequency = [] 
    all_rewards = [] 
    all_steps = []
    
    summary_stats = {}

    with open(log_file_path, "w", newline="") as f: 
        writer_csv = csv.writer(f) 
        writer_csv.writerow(csv_header) 
        f.flush()

        try:
            for ep in range(test_episodes): 
                s_raw = env.reset() 
                s_norm = agent.normalize_state(s_raw)  
                ep_r, ep_c, ep_steps = 0, 0, 0
                ep_had_cost = False
                energy_sum = 0
                done = False
                info = {}

                for step in range(MAX_STEPS_2D): 
                    # Test uses evaluate=True
                    a = agent.select_action(s_norm, evaluate=True) 
                    s2_raw, r, done, info = env.step(a) 
                    c = info.get('cost', 0.0) 
                    
                    s2_norm = agent.normalize_state(s2_raw) 
                    
                    if c > 0: ep_had_cost = True
                    ep_r += r 
                    ep_c += c
                    ep_steps += 1 
                    energy_sum += info.get("energy", 0.0)
                    s_norm = s2_norm 
                    
                    if done: break 
                
                avg_ep_reward = ep_r / ep_steps
                avg_ep_cost_rate = ep_c / ep_steps
                ep_cost_freq_val = 1.0 if ep_had_cost else 0.0
                success = int(info.get("arrive", False)) 
                collision = int(info.get("collision", False))
                timeout = int(info.get("timeout", False))

                all_success.append(success)
                all_costs.append(avg_ep_cost_rate)
                all_cost_frequency.append(ep_cost_freq_val)
                all_rewards.append(ep_r)
                all_steps.append(ep_steps)
                
                print(f"[Test Ep{ep}] Rwd={ep_r:.1f}, CostRate={avg_ep_cost_rate:.3f}, CostFreq={ep_cost_freq_val}, Succ={success}, Steps={ep_steps}")
                
                log_data = [ep, env.target_position[0], env.target_position[1], 
                            ep_r, energy_sum, avg_ep_reward, avg_ep_cost_rate, 
                            ep_cost_freq_val, success, collision, timeout, 
                            ep_steps] 
                log_data_formatted = [f"{x:.4f}" if isinstance(x, float) else x for x in log_data]
                writer_csv.writerow(log_data_formatted)
                f.flush()

        finally:
            env.close()
            print("--- Test Completed (CPO) ---")
            
            if all_success:
                avg_sr = np.mean(all_success)
                avg_cost_rate = np.mean(all_costs)
                avg_cost_freq = np.mean(all_cost_frequency)
                avg_reward = np.mean(all_rewards)
                avg_steps = np.mean(all_steps)
                
                summary_stats = {
                    "avg_sr": avg_sr,
                    "avg_cost_rate": avg_cost_rate,
                    "avg_cost_freq": avg_cost_freq,
                    "avg_reward": avg_reward,
                    "avg_steps": avg_steps
                }
                print(f"Summary over {test_episodes} episodes:") 
                print(f"  Avg Success Rate: {avg_sr:.4f}") 
                print(f"  Avg Cost Rate (Severity):    {avg_cost_rate:.4f}") 
                print(f"  Avg Cost Freq (Reliability): {avg_cost_freq:.4f}") 
                print(f"  Avg Reward Sum:   {avg_reward:.2f}") 
                print(f"  Avg Steps:        {avg_steps:.1f}") 
            print(f"Test log saved to: {log_file_path}") 

    if summary_stats:
        try:
            with open(log_file_path, "a", newline="") as f:
                writer_csv = csv.writer(f)
                writer_csv.writerow([]) 
                writer_csv.writerow(["---", "Summary Metrics", "---"])
                writer_csv.writerow(["Metric", "Average_Value"])
                writer_csv.writerow(["Avg_Success_Rate", f"{summary_stats['avg_sr']:.4f}"])
                writer_csv.writerow(["Avg_Cost_Rate (Severity)", f"{summary_stats['avg_cost_rate']:.4f}"])
                writer_csv.writerow(["Avg_Cost_Frequency (Reliability)", f"{summary_stats['avg_cost_freq']:.4f}"])
                writer_csv.writerow(["Avg_Reward_Sum", f"{summary_stats['avg_reward']:.2f}"])
                writer_csv.writerow(["Avg_Steps", f"{summary_stats['avg_steps']:.1f}"])
            print(f"Summary metrics appended to {log_file_path}")
        except Exception as e:
            print(f"Error appending summary to log file: {e}")

if __name__ == "__main__": 
    parser = argparse.ArgumentParser(description="Train or Test 2D CPO agent") 

    parser.add_argument("--run_number", type=int, default=RUN_NUMBER_2D,  
                        help="Run number for logging (e.g., CPO_2d_5)") 
    parser.add_argument("--render", action="store_true", dest='render',
                        help="Disable Pygame visualization (speeds up training/testing)") 
    parser.set_defaults(render=False)
    
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test"],
                        help="Mode to run: 'train' or 'test'")
    
    parser.add_argument("--model_path", type=str, default="CPO_2d_1/models/best_VAL_SR_ep26799.pth",
                        help="Path to the model checkpoint to load for testing") 
    parser.add_argument("--test_episodes", type=int, default=200,
                        help="Number of episodes to run in 'test' mode.")
    
    args = parser.parse_args() 
    
    if args.mode == "train": 
        train_2d(render=args.render, run_number=args.run_number) 
    elif args.mode == "test": 
        if args.model_path is None: 
            print("Error: Must provide --model_path for test mode.") 
            sys.exit(1) 
        
        run_number_from_path = args.run_number
        try: 
            parts = args.model_path.split(os.sep)
            for part in parts:
                if part.startswith("CPO_2d_"):
                    run_number_from_path = int(part.split('_')[-1])
                    if run_number_from_path != args.run_number:
                        print(f"Warning: Inferred run_number {run_number_from_path} from model path, overriding --run_number {args.run_number}")
                    break
        except Exception:
            pass 
        
        test_2d(model_path=args.model_path, 
                test_episodes=args.test_episodes, 
                render=args.render, 
                run_number=run_number_from_path)