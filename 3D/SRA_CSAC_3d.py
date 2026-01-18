# SRA_CSAC_3d.py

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

# [关键] 从 common 导入基类和配置
from common_env_utils import *

# 3D 任务运行编号
RUN_NUMBER_3D = 3
MAX_EPISODES = 3000

DENSE_PENALTY = 0.5 

# [硬件配置]
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

# =================================================================
# 1. SRA 专用环境 (继承基类，实现具体的 Reward/Cost)
# =================================================================
class SRA_AirSimEnv(BaseAirSim3DEnv):
    def step(self, action):
        # 1. 执行动作 (调用基类物理方法)
        cmd_vx, cmd_vy, cmd_vz, cmd_yaw = self.apply_action_physics(action)
        
        # 2. 基础计算
        dist = np.linalg.norm(self.pos - self.target_position)
        progress = self.last_distance - dist
        self.last_distance = dist
        
        reward = progress * 0.1 + 0.05 / (1 + dist)

        # 航向对齐奖励 (Heading Alignment)
        if np.linalg.norm(self.vel) > 0.1: # 只有动起来才算
            # 计算速度单位向量
            vel_dir = self.vel / np.linalg.norm(self.vel)
            # 计算目标方向单位向量
            target_vec = self.target_position - self.pos
            target_dir = target_vec / (np.linalg.norm(target_vec) + 1e-6)
            
            # 点积：1.0 表示正对目标，-1.0 表示背对目标
            cosine_sim = np.dot(vel_dir, target_dir)
            
            # 奖励系数建议 0.05 ~ 0.1
            # 只有当它大概朝向目标时才给正分，防止它为了转圈而刷分
            heading_reward = 0.1 * cosine_sim
            reward += heading_reward

        
        energy_penalty = (cmd_vx**2 + cmd_vy**2 + cmd_vz**2) * 0.005 + \
                         (abs(cmd_yaw) / MAX_YAW_RATE) * 0.05
        reward -= energy_penalty
            
        done = False
        cost_val = 0.0 
        
        info = {
            "arrive": False, "collision": False, "timeout": False, 
            "cost": 0.0, "cost_event": 0.0, "energy": float(energy_penalty)
        }
        
        # 3. 状态判定 (SRA 特有逻辑)
        assert self.client is not None
        coll_info = self.client.simGetCollisionInfo()
        
        in_dense = False
        for zone in self.active_dense_zones:
            if np.linalg.norm(self.pos[0:2] - zone["center"]) < zone["radius"]:
                in_dense = True
                break

        if self.pos[2] < SAFE_ALTITUDE_MAX:
            reward -= HEIGHT_PENALTY 

        if in_dense:
            cost_val = DENSE_PENALTY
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

                
        info["cost"] = cost_val
        return self.get_state(), float(reward), done, info

# =================================================================
# 2. 基础组件 (Buffer, Networks)
# =================================================================
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)
    def add(self, s, a, r, c, s2, d):
        self.buffer.append((s, a, r, c, s2, d))
    def sample(self, batch_size):
        trans = random.sample(self.buffer, batch_size)
        s, a, r, c, s2, d = zip(*trans)
        return (np.array(s), np.array(a), np.array(r).reshape(-1, 1),
                np.array(c).reshape(-1, 1), np.array(s2), np.array(d).reshape(-1, 1))
    def size(self): return len(self.buffer)

class GaussianPolicy(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=HIDDEN_DIM):
        super(GaussianPolicy, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU()
        )
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)
    def forward(self, x):
        x = self.net(x)
        return self.mean(x), torch.clamp(self.log_std(x), -20, 2)
    def sample(self, state):
        mean, log_std = self.forward(state)
        normal = torch.distributions.Normal(mean, log_std.exp())
        x_t = normal.rsample()
        action = torch.tanh(x_t)
        log_prob = normal.log_prob(x_t) - torch.log(1 - action.pow(2) + 1e-6)
        return action, log_prob.sum(1, keepdim=True)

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

class LambdaNetwork(nn.Module):
    def __init__(self, state_dim, hidden_dim=128):
        super(LambdaNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim//2)
        self.fc3 = nn.Linear(hidden_dim//2, 1)

    def forward(self, s):
        x = F.relu(self.fc1(s))
        x = F.relu(self.fc2(x))
        # 使用 softplus 确保非负；也可用 sigmoid*scale
        lam = F.softplus(self.fc3(x))  # 输出 > 0
        # 可选：限制上界，例如 clamp
        lam = torch.clamp(lam, min=0.0, max=25.0)
        return lam  # shape [batch, 1]

# =================================================================
# 3. SRA-CSAC Agent
# =================================================================
class CSACAgent:
    def __init__(self, state_dim, action_dim):
        self.device = DEVICE
        self.action_dim = action_dim
        
        self.policy = GaussianPolicy(state_dim, action_dim).to(self.device)
        self.policy_opt = optim.Adam(self.policy.parameters(), lr=LR)
        
        self.q1 = QNetwork(state_dim, action_dim).to(self.device)
        self.q2 = QNetwork(state_dim, action_dim).to(self.device)
        self.q1_target = QNetwork(state_dim, action_dim).to(self.device)
        self.q2_target = QNetwork(state_dim, action_dim).to(self.device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        self.q_opt = optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=LR)
        
        self.qc = QNetwork(state_dim, action_dim).to(self.device)
        self.qc_target = QNetwork(state_dim, action_dim).to(self.device)
        self.qc_target.load_state_dict(self.qc.state_dict())
        self.qc_opt = optim.Adam(self.qc.parameters(), lr=LR)
        
        self.target_entropy = -action_dim
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_opt = optim.Adam([self.log_alpha], lr=LR)
        
        self.lambda_net = LambdaNetwork(state_dim).to(self.device)
        self.lambda_opt = optim.Adam(self.lambda_net.parameters(), lr=LR)
        
        self.replay = ReplayBuffer(BUFFER_SIZE)
        self.state_mean = None
        self.state_std = None
        self.best_val_sr = float('-inf')
        self.lambda_reg_coef = 1e-3
        self.cost_limit = 0.1

    def normalize(self, s):
        if self.state_mean is None: return s
        return (s - self.state_mean) / self.state_std

    def select_action(self, state, evaluate=False):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        if evaluate:
            mean, _ = self.policy(state)
            return torch.tanh(mean).cpu().data.numpy().flatten()
        else:
            action, _ = self.policy.sample(state)
            return action.cpu().data.numpy().flatten()

    def update(self, batch_size):
        if self.replay.size() < UPDATE_AFTER: return 0.0, 0.0
        
        s, a, r, c, s2, d = self.replay.sample(batch_size)
        s = torch.FloatTensor(s).to(self.device)
        a = torch.FloatTensor(a).to(self.device)
        r = torch.FloatTensor(r).to(self.device)
        c = torch.FloatTensor(c).to(self.device)
        s2 = torch.FloatTensor(s2).to(self.device)
        d = torch.FloatTensor(d).to(self.device)
        
        lam_s = self.lambda_net(s) 
        lam_detached = lam_s.detach()
        
        with torch.no_grad():
            a2, logp2 = self.policy.sample(s2)
            qc_pi_tgt = self.qc_target(s2, a2)
            qc_target = c + GAMMA * (1-d) * qc_pi_tgt
            q1_pi_tgt = self.q1_target(s2, a2); q2_pi_tgt = self.q2_target(s2, a2)
            min_q_tgt = torch.min(q1_pi_tgt, q2_pi_tgt)
            alpha = self.log_alpha.exp()
            q_target = r + GAMMA * (1-d) * (min_q_tgt - alpha * logp2)

        q1_loss = F.smooth_l1_loss(self.q1(s, a), q_target)
        q2_loss = F.smooth_l1_loss(self.q2(s, a), q_target)
        self.q_opt.zero_grad(); (q1_loss + q2_loss).backward(); self.q_opt.step()
        
        qc_loss = F.mse_loss(self.qc(s, a), qc_target)
        self.qc_opt.zero_grad(); qc_loss.backward(); self.qc_opt.step()
        
        new_a, logp = self.policy.sample(s)
        q1_new = self.q1(s, new_a); q2_new = self.q2(s, new_a)
        min_q = torch.min(q1_new, q2_new); qc_new = self.qc(s, new_a)
        
        policy_loss = (alpha * logp - (min_q - lam_detached * qc_new)).mean()
        self.policy_opt.zero_grad(); policy_loss.backward(); self.policy_opt.step()
        
        alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad(); alpha_loss.backward(); self.alpha_opt.step()
        
        
        lambda_loss_term = - (lam_s * (qc_new.detach() - self.cost_limit)).mean()
        lambda_reg = self.lambda_reg_coef * lam_s.mean()
        lambda_loss = lambda_loss_term + lambda_reg
        # lambda_loss = - (lam_s * (qc_new.detach() - self.cost_limit)).mean()
        self.lambda_opt.zero_grad(); lambda_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.lambda_net.parameters(), 5.0); self.lambda_opt.step()
        
        for p, tgt in zip(self.q1.parameters(), self.q1_target.parameters()): 
            tgt.data.copy_(TAU * p.data + (1 - TAU) * tgt.data)
        for p, tgt in zip(self.q2.parameters(), self.q2_target.parameters()): 
            tgt.data.copy_(TAU * p.data + (1 - TAU) * tgt.data)
        for p, tgt in zip(self.qc.parameters(), self.qc_target.parameters()): 
            tgt.data.copy_(TAU * p.data + (1 - TAU) * tgt.data)
            
        return lam_s.mean().item(), qc_new.mean().item()

    def save_checkpoint(self, path):
        torch.save({
            'policy': self.policy.state_dict(), 
            'policy_opt': self.policy_opt.state_dict(),
            'q1': self.q1.state_dict(), 
            'q1_opt': self.q_opt.state_dict(),
            'q2': self.q2.state_dict(),
            'qc': self.qc.state_dict(), 
            'qc_opt': self.qc_opt.state_dict(),
            'log_alpha': self.log_alpha, 
            'alpha_opt': self.alpha_opt.state_dict(),
            'lambda_net': self.lambda_net.state_dict(), 
            'lambda_opt': self.lambda_opt.state_dict(),
            'mean': self.state_mean, 
            'std': self.state_std,
            'best_val_sr': self.best_val_sr, 
            'cost_limit': self.cost_limit
        }, path)

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(ckpt['policy'])
        self.q1.load_state_dict(ckpt['q1'])
        self.q2.load_state_dict(ckpt['q2'])
        self.qc.load_state_dict(ckpt['qc'])
        self.log_alpha.data = ckpt['log_alpha'].data
        self.lambda_net.load_state_dict(ckpt['lambda_net'])
        self.state_mean = ckpt['mean']
        self.state_std = ckpt['std']
        self.best_val_sr = ckpt.get('best_val_sr', -1.0)
        self.cost_limit = ckpt.get('cost_limit', 0.1)
        try:
            self.policy_opt.load_state_dict(ckpt['policy_opt'])
            self.q_opt.load_state_dict(ckpt['q1_opt'])
            self.qc_opt.load_state_dict(ckpt['qc_opt'])
            self.alpha_opt.load_state_dict(ckpt['alpha_opt'])
            self.lambda_opt.load_state_dict(ckpt['lambda_opt'])
            print(f"[Agent] Full state restored. Val SR: {self.best_val_sr:.2f}")
        except: print("[Agent] Weights loaded (no optimizer state).")

# =================================================================
# 4. 训练与测试循环
# =================================================================
def setup_run_directory(run_number): 
    run_dir = f"SRA_CSAC_3d_{run_number}"  
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "models"), exist_ok=True)
    print(f"Created run directory: {run_dir}") 
    return run_dir, os.path.join(run_dir, "logs"), os.path.join(run_dir, "models")

def train_3d(run_number=RUN_NUMBER_3D, max_episodes=2000, resume=True):
    print(f"--- Starting 3D Training (Run {run_number}) ---")
    print(f"Device: {DEVICE}")
    
    run_dir, logs_dir, models_dir = setup_run_directory(run_number)
    log_file_path = os.path.join(run_dir, "train_SRA_CSAC_3d.csv")
    csv_mode = 'a' if os.path.exists(log_file_path) and resume else 'w'
    
    env = SRA_AirSimEnv() 
    agent = CSACAgent(env.state_dim, env.action_dim)
    
    start_ep = 0
    if resume:
        checkpoints = glob.glob(os.path.join(models_dir, "checkpoint_ep*.pth"))
        if checkpoints:
            latest = max(checkpoints, key=lambda x: int(x.split('_ep')[-1].split('.')[0]))
            start_ep = int(latest.split('_ep')[-1].split('.')[0])
            print(f"[Resume] From Episode {start_ep}...")
            agent.load_checkpoint(latest)
        else:
            print("[Resume] New start.")
            env.compute_normalization_stats()
            agent.state_mean = env.state_mean
            agent.state_std = env.state_std
    else:
        env.compute_normalization_stats()
        agent.state_mean = env.state_mean
        agent.state_std = env.state_std

    writer = SummaryWriter(os.path.join(logs_dir, 'train_SRA_CSAC_3d'))
    f = open(log_file_path, csv_mode, newline="")
    writer_csv = csv.writer(f)
    
    # 2D 对齐版日志表头 (int 标识状态)
    if csv_mode == 'w':
        csv_header = ["episode", "target_x", "target_y", "target_z", 
                      "energy", "reward_sum", "avg_reward", 
                      "success", "collision", "timeout", "lambda_mean", "steps", 
                      "cost_rate", "recent_cost_rate", "cost_frequency", 
                      "recent_cost_freq", "val_sr", "recent_sr"]
        writer_csv.writerow(csv_header)
        f.flush()
        
    success_history = collections.deque(maxlen=100)
    cost_history = collections.deque(maxlen=100)
    cost_frequency_history = collections.deque(maxlen=100)
    
    ep = start_ep 
    
    while ep < max_episodes:
        try:
            s_raw = env.reset()
            s = agent.normalize(s_raw)
            ep_r = 0; ep_c = 0; steps = 0; done = False
            last_lam = 0; last_qc = 0; info = {}
            ep_had_cost = False
            energy_sum = 0.0
            
            for t in range(MAX_STEPS_3D):
                a = agent.select_action(s)
                s2_raw, r, done, info = env.step(a) 
                c = info.get("cost", 0.0)
                s2 = agent.normalize(s2_raw)
                real_done = False if info.get("timeout") else done
                
                agent.replay.add(s, a, r, c, s2, float(real_done))
                if agent.replay.size() > BATCH_SIZE:
                    last_lam, last_qc = agent.update(BATCH_SIZE)
                    
                s = s2
                ep_r += r
                current_cost_event = info.get("cost_event", 0.0)
                ep_c += current_cost_event
                if current_cost_event > 0: ep_had_cost = True
                energy_sum += info.get("energy", 0.0)
                steps += 1
                
                if done: break
            
            # 状态转为 int 0/1
            success = int(info.get("arrive", False))
            collision = int(info.get("collision", False))
            timeout = int(info.get("timeout", False))
            
            # 历史统计
            success_history.append(success)
            recent_sr = sum(success_history) / len(success_history)
            
            cost_rate = ep_c / steps if steps > 0 else 0
            cost_history.append(cost_rate)
            recent_cost_rate = sum(cost_history) / len(cost_history)
            
            cost_freq_val = 1.0 if ep_had_cost else 0.0
            cost_frequency_history.append(cost_freq_val)
            recent_cost_freq = sum(cost_frequency_history) / len(cost_frequency_history)
            
            avg_ep_reward = ep_r / steps if steps > 0 else 0
            
            # SRA 自适应逻辑 (硬编码参数)
            if len(success_history) >= 100: 
                new_limit = 0.01 + 0.2 * (0.8 - recent_sr)
                new_limit = np.clip(new_limit, 0.01, 0.2)
                agent.cost_limit = 0.9 * agent.cost_limit + 0.1 * new_limit  

            # 终端打印
            print(f"[Ep {ep}] R={ep_r:.1f} Succ={success} Coll={collision} Time={timeout} CR={cost_rate:.3f} CF={cost_freq_val:.2f} Steps={steps} SR={recent_sr:.2f}")
            
            # 验证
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
            
            # Tensorboard
            writer.add_scalar("Train/Reward", ep_r, ep)
            writer.add_scalar("Train/Cost", ep_c, ep)
            writer.add_scalar("Train/CostFreq", cost_freq_val, ep)
            writer.add_scalar("Train/Success", success, ep)
            writer.add_scalar("Train/Lambda", last_lam, ep)
            writer.add_scalar("Train/CostLimit", agent.cost_limit, ep)
            
            tgt = env.target_position
            # CSV 写入 
            log_data = [
                ep, tgt[0], tgt[1], tgt[2],
                energy_sum, ep_r, avg_ep_reward,
                success, collision, timeout, last_lam, steps,
                cost_rate, recent_cost_rate, cost_freq_val, recent_cost_freq, val_sr, recent_sr
            ]
            writer_csv.writerow([f"{x:.4f}" if isinstance(x, float) else x for x in log_data])
            f.flush()
            
            if (ep+1) % 50 == 0:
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

def test_3d(model_path, test_episodes=50, run_number=RUN_NUMBER_3D):
    print(f"--- Starting 3D Test (SRA-CSAC) ---")
    print(f"Loading model from: {model_path}")
    
    run_dir, _, _ = setup_run_directory(run_number)
    test_logs_dir = os.path.join(run_dir, "test_SRA_CSAC_3d")
    os.makedirs(test_logs_dir, exist_ok=True)
    model_name = os.path.splitext(os.path.basename(model_path))[0] 
    log_file = os.path.join(test_logs_dir, f"test_{model_name}.csv")
    
    env = SRA_AirSimEnv()
    agent = CSACAgent(env.state_dim, env.action_dim)
    try:
        agent.load_checkpoint(model_path)
        print("Model loaded successfully.")
    except Exception as e:
        import traceback
        print(f"[Fatal Error] Failed to load model: {e}")
        traceback.print_exc() # 打印完整堆栈
        env.close()
        return

    all_success = []; all_costs = []; all_cost_freq = []; all_rewards = []; all_steps = []
    
    # 3D Test Log Header (Aligned with 2D + target_z)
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
                s_norm = agent.normalize(s_raw)
                ep_r=0; ep_c=0; steps=0; had_cost=0; energy=0; done=False; info={}
                
                for t in range(MAX_STEPS_3D):
                    a = agent.select_action(s_norm, evaluate=True)
                    s2_raw, r, done, info = env.step(a)
                    s2_norm = agent.normalize(s2_raw)
                    
                    if info.get("cost_event", 0) > 0: had_cost = 1
                    ep_r += r; ep_c += info.get("cost_event", 0); steps += 1
                    energy += info.get("energy", 0)
                    s_norm = s2_norm
                    if done: break
                
                success = int(info.get("arrive", False))
                collision = int(info.get("collision", False))
                timeout = int(info.get("timeout", False))
                cr = ep_c / steps if steps>0 else 0
                
                all_success.append(success); all_costs.append(cr); all_cost_freq.append(had_cost)
                all_rewards.append(ep_r); all_steps.append(steps)
                
                print(f"[Test {ep}] R={ep_r:.1f}, C_Freq={had_cost}, Succ={success}")
                
                tgt = env.target_position
                log_data = [ep, tgt[0], tgt[1], tgt[2], ep_r, energy, ep_r/steps, 
                            cr, had_cost, success, collision, timeout, steps]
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
    parser.add_argument("--model_path", type=str, default="SRA_CSAC_3d_3/models/best_VAL_SR.pth") 
    parser.add_argument("--test_episodes", type=int, default=200)
    args = parser.parse_args()
    
    if args.mode == "train": train_3d(args.run_number, max_episodes=MAX_EPISODES, resume=args.resume) 
    else: test_3d(args.model_path, args.test_episodes, args.run_number)