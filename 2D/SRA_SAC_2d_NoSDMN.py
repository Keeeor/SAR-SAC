# SRA_SAC_2d_NoSDMN.py
# Variant C: w/o SDMN (State-Dependent Multiplier Network)
# Based on Variant A (Full Decoupled), but replaces LambdaNetwork with a global learnable scalar.
# Retains ACC.

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
import collections
import os
import csv
import math
from torch.utils.tensorboard.writer import SummaryWriter

# 导入通用设置
from common_env_utils import *

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
RUN_NUMBER_2D = 1  # 实验编号 C (w/o SDMN)

class ReplayBuffer: 
    def __init__(self, capacity): 
        self.buffer = collections.deque(maxlen=capacity) 
    def add(self, s, a, r, s2, d, cost=0.0):
        self.buffer.append((s, a, r, s2, d, cost)) 
    def sample(self, batch_size): 
        trans = random.sample(self.buffer, batch_size) 
        s, a, r, s2, d, c = zip(*trans) 
        return (np.array(s), np.array(a), np.array(r).reshape(-1, 1), 
                np.array(s2), np.array(d).reshape(-1, 1), 
                np.array(c).reshape(-1, 1))  
    def size(self): 
        return len(self.buffer) 

# =================================================================
# SRA-SAC Agent (No SDMN Variant)
# =================================================================
class SACAgent: 
    def __init__(self, state_dim, action_dim, hidden_dim=HIDDEN_DIM): 
        self.action_dim = action_dim 
        self.device = DEVICE 
        
        # --- Policy ---
        self.policy = GaussianPolicy(state_dim, action_dim, hidden_dim).to(self.device) 
        self.policy_opt = optim.Adam(self.policy.parameters(), lr=LR) 
        
        # --- Decoupled Critics (Same as Full) ---
        self.q1 = QNetwork(state_dim, action_dim, hidden_dim).to(self.device) 
        self.q2 = QNetwork(state_dim, action_dim, hidden_dim).to(self.device) 
        self.target_q1 = QNetwork(state_dim, action_dim, hidden_dim).to(self.device) 
        self.target_q2 = QNetwork(state_dim, action_dim, hidden_dim).to(self.device) 
        self.q1_opt = optim.Adam(self.q1.parameters(), lr=LR) 
        self.q2_opt = optim.Adam(self.q2.parameters(), lr=LR) 
        
        self.qc1 = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_qc1 = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.qc1_opt = optim.Adam(self.qc1.parameters(), lr=LR)
        
        for target_param, param in zip(self.target_q1.parameters(), self.q1.parameters()): 
            target_param.data.copy_(param.data) 
        for target_param, param in zip(self.target_q2.parameters(), self.q2.parameters()): 
            target_param.data.copy_(param.data) 
        for target_param, param in zip(self.target_qc1.parameters(), self.qc1.parameters()): 
            target_param.data.copy_(param.data)

        # --- Alpha ---
        self.target_entropy = -action_dim 
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device) 
        self.alpha = self.log_alpha.exp() 
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=LR) 
        
        # --- [修改] Lambda (Global Scalar, No Network) ---
        # 移除 LambdaNetwork，使用全局 log_lambda
        self.log_lambda = torch.zeros(1, requires_grad=True, device=self.device)
        self.lambda_optimizer = optim.Adam([self.log_lambda], lr=LR)
        
        self.cost_limit = 0.1   
        # 注意: 对于全局标量，通常不需要 reg_coef 或者需要调整，这里暂时保持一致或设为0
        # 为了公平对比，如果 Full 版有 reg，这里也可以保留一个微小的正则项倾向于 0
        self.lambda_reg_coef = 1e-3 
        
        # Utils
        self.replay = ReplayBuffer(BUFFER_SIZE) 
        self.best_avg_reward = float('-inf') 
        self.best_success_rate = float('-inf') 
        self.state_mean = np.zeros(state_dim, dtype=np.float32)
        self.state_std = np.ones(state_dim, dtype=np.float32)

    def set_norm_stats(self, mean, std):
        self.state_mean = mean
        self.state_std = std

    def normalize_state(self, s):
        return (s - self.state_mean) / self.state_std

    def select_action(self, state, evaluate=False): 
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device) 
        mean, log_std, action, _ = self.policy.sample(state_tensor) 
        if evaluate: 
            action = torch.tanh(mean) 
        return action.cpu().data.numpy().flatten() 

    def update(self, batch_size=BATCH_SIZE): 
        if self.replay.size() < UPDATE_AFTER: return 
        if self.replay.size() < batch_size: return 
        
        lambda_val_scalar = 0.0
        
        for _ in range(NUM_UPDATES): 
            s, a, r, s2, done, cost = self.replay.sample(batch_size) 
            s = torch.FloatTensor(s).to(self.device) 
            a = torch.FloatTensor(a).to(self.device) 
            r = torch.FloatTensor(r).to(self.device) 
            s2 = torch.FloatTensor(s2).to(self.device) 
            done = torch.FloatTensor(done).to(self.device) 
            cost = torch.FloatTensor(cost).to(self.device) 
            
            # 1. Update Critics
            with torch.no_grad(): 
                next_action, next_log_prob = self.policy.sample(s2)[2:] 
                
                # Reward Target
                next_q1 = self.target_q1(s2, next_action) 
                next_q2 = self.target_q2(s2, next_action) 
                min_next_q = torch.min(next_q1, next_q2).view(-1,1) 
                target_q = r + GAMMA * (1 - done) * (min_next_q - self.alpha * next_log_prob.view(-1,1)) 
                
                # Cost Target
                next_qc1 = self.target_qc1(s2, next_action)
                target_qc = cost + GAMMA * (1 - done) * next_qc1
            
            # Update Qr
            q1_loss = F.smooth_l1_loss(self.q1(s, a), target_q) 
            q2_loss = F.smooth_l1_loss(self.q2(s, a), target_q) 
            self.q1_opt.zero_grad(); q1_loss.backward(); self.q1_opt.step() 
            self.q2_opt.zero_grad(); q2_loss.backward(); self.q2_opt.step() 
            
            # Update Qc
            qc1_loss = F.smooth_l1_loss(self.qc1(s, a), target_qc)
            self.qc1_opt.zero_grad(); qc1_loss.backward(); self.qc1_opt.step()

            # 2. Update Policy
            new_action, logp_pi = self.policy.sample(s)[2:] 
            
            q_new_actions = torch.min(self.q1(s, new_action), self.q2(s, new_action))
            qc_new_actions = self.qc1(s, new_action)
            
            # [修改] 获取全局 Lambda (Scalar)
            # 限制范围 (0 ~ 50.0)
            lambda_val = torch.clamp(self.log_lambda.exp(), min=0.0, max=25.0)
            lambda_detached = lambda_val.detach()
            
            # Lagrangian Objective: alpha * log_p - Qr + lambda * Qc
            policy_loss = (self.alpha * logp_pi - q_new_actions + lambda_detached * qc_new_actions).mean() 
            
            self.policy_opt.zero_grad(); policy_loss.backward(); self.policy_opt.step() 
            
            # 3. Update Alpha
            alpha_loss = -(self.log_alpha * (logp_pi + self.target_entropy).detach()).mean() 
            self.alpha_optimizer.zero_grad(); alpha_loss.backward(); self.alpha_optimizer.step() 
            self.alpha = self.log_alpha.exp() 
            
            # 4. Soft Update
            for p, t in zip(self.q1.parameters(), self.target_q1.parameters()): 
                t.data.copy_(TAU * p.data + (1 - TAU) * t.data) 
            for p, t in zip(self.q2.parameters(), self.target_q2.parameters()): 
                t.data.copy_(TAU * p.data + (1 - TAU) * t.data) 
            for p, t in zip(self.qc1.parameters(), self.target_qc1.parameters()): 
                t.data.copy_(TAU * p.data + (1 - TAU) * t.data) 
            
            # 5. [修改] Update Lambda (Global)
            # Minimize lambda * (Qc_avg - Limit)
            # 使用 detached Qc 估计值
            qc_pred = self.qc1(s, a).detach()
            # 计算 Batch 平均违反程度
            violation = (qc_pred - self.cost_limit).mean()
            
            lambda_loss = - (lambda_val * violation) + self.lambda_reg_coef * lambda_val
            
            self.lambda_optimizer.zero_grad() 
            lambda_loss.backward() 
            self.lambda_optimizer.step() 
            
            lambda_val_scalar = lambda_val.item()
            
        return lambda_val_scalar, 0.0 # No std for scalar lambda
    
    def save_checkpoint(self, path): 
        checkpoint = { 'policy_state_dict': self.policy.state_dict(), 'state_mean': self.state_mean, 'state_std': self.state_std }
        torch.save(checkpoint, path) 
    def load_checkpoint(self, path): 
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.state_mean = checkpoint['state_mean']
        self.state_std = checkpoint['state_std']
        print(f"Normalization stats loaded.")

# =================================================================
# 环境与主循环 (保持与 Full 版一致，保留 ACC)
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
        energy_penalty = (linear_speed / MAX_LINEAR_SPEED) * 0.01 + (abs(yaw_rate) / MAX_YAW_RATE) * 0.01
        reward -= energy_penalty 
        done = False 
        info = { "energy": float(energy_penalty), "cost": 0.0, "cost_event": 0.0, "arrive": False, "collision": False, "timeout": False }
        if self.is_in_fixed_obstacle(self.pos) or np.any(np.abs(self.pos) > BOUNDARY): 
            reward -= 15.0  
            done = True 
            info["collision"] = True 
        elif self.is_in_dense_zone(self.pos): 
            info["cost"] = 0.5      
            info["cost_event"] = 1.0 
        elif dist < ARRIVE_DISTANCE_2D: 
            reward += 20.0  
            done = True 
            info["arrive"] = True 
        elif self.step_count >= MAX_STEPS_2D: 
            reward -= 5.0  
            done = True 
            info["timeout"] = True 
        self.render()  
        return s2, float(reward), done, info 

def setup_run_directory(run_number): 
    run_dir = f"SRA_SAC_2d_NoSDMN_{run_number}"  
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
    
    run_dir, logs_dir, models_dir = setup_run_directory(run_number) 
    writer = SummaryWriter(os.path.join(logs_dir, 'train')) 
    log_file_path = os.path.join(run_dir, "train_log.csv") 
    
    env = Simple2DEnv(render_mode=render) 
    agent = SACAgent(env.state_dim, env.action_dim) 

    with open(log_file_path, "w", newline="") as f: 
        writer_csv = csv.writer(f) 
        csv_header = ["episode", "target_x", "target_y", 
                      "energy", "reward_sum", "avg_reward", 
                      "success", "collision", "timeout", "lambda_mean", "steps", 
                      "cost_rate", "recent_cost_rate", "cost_frequency", 
                      "recent_cost_freq", "recent_sr"]  
        writer_csv.writerow(csv_header) 
        f.flush() 

        try: 
            env.compute_normalization_stats() 
            agent.set_norm_stats(env.state_mean, env.state_std)
            
            success_history = collections.deque(maxlen=100) 
            cost_history = collections.deque(maxlen=100) 
            cost_frequency_history = collections.deque(maxlen=100) 
            best_val_sr_path = None

            print("Starting 2D training (Variant C: No SDMN)...") 

            for ep in range(TOTAL_MAX_EPISODES_2D): 
                s_raw = env.reset() 
                s_norm = agent.normalize_state(s_raw)  
                ep_reward = 0.0; ep_cost = 0.0; ep_steps = 0; energy_sum = 0.0; ep_had_cost = False 
                lambda_mean_val = 0.0 
                done = False; info = {}  

                for step in range(MAX_STEPS_2D): 
                    a = agent.select_action(s_norm) 
                    s2_raw, r, done, info = env.step(a) 
                    s2_norm = agent.normalize_state(s2_raw) 
                    
                    cost = info.get("cost", 0.0)           
                    cost_event = info.get("cost_event", 0.0) 
                    if cost_event > 0: ep_had_cost = True

                    real_done = False if info.get("timeout") else done
                    agent.replay.add(s_norm, a, r, s2_norm, float(real_done), cost) 
                    
                    ep_reward += r; ep_cost += cost_event; ep_steps += 1 
                    energy_sum += info.get("energy", 0.0)
                    
                    if step % UPDATE_EVERY == 0: 
                        update_stats = agent.update(batch_size=BATCH_SIZE) 
                        if update_stats: lambda_mean_val, _ = update_stats 
                    
                    s_norm = s2_norm 
                    if done: break 
                
                avg_ep_reward = ep_reward / ep_steps 
                avg_ep_cost_rate = ep_cost / ep_steps 
                ep_cost_freq_val = 1.0 if ep_had_cost else 0.0 
                success = int(info.get("arrive", False)) 
                collision = int(info.get("collision", False)) 
                timeout = int(info.get("timeout", False)) 

                success_history.append(success); cost_history.append(avg_ep_cost_rate); cost_frequency_history.append(ep_cost_freq_val) 
                recent_sr = sum(success_history) / len(success_history) 
                recent_cost_rate = sum(cost_history) / len(cost_history) 
                recent_cost_freq = sum(cost_frequency_history) / len(cost_frequency_history)

                print(f"[Ep{ep}] Rwd={ep_reward:.1f}, Succ={success}, λ={lambda_mean_val:.3f}, Steps={ep_steps}, CostRate={avg_ep_cost_rate:.3f}, SR={recent_sr:.2f}") 

                writer.add_scalar("train/reward_sum", ep_reward, ep) 
                writer.add_scalar("train/success", success, ep) 
                writer.add_scalar("train/lambda_mean", lambda_mean_val, ep) 
                
                log_data = [ep, env.target_position[0], env.target_position[1], energy_sum, ep_reward, avg_ep_reward, success, collision, timeout, lambda_mean_val, ep_steps, avg_ep_cost_rate, recent_cost_rate, ep_cost_freq_val, recent_cost_freq, recent_sr] 
                writer_csv.writerow([f"{x:.4f}" if isinstance(x, float) else x for x in log_data])
                f.flush()  

                # --- [ACC 保留] ---
                if len(success_history) >= success_history.maxlen:   
                    new_cost_limit = 0.01 + 0.2 * (0.8 - recent_sr)
                    new_cost_limit = np.clip(new_cost_limit, 0.01, 0.2)   
                    agent.cost_limit = 0.9 * agent.cost_limit + 0.1 * new_cost_limit  
                    writer.add_scalar("train/dynamic_cost_limit", agent.cost_limit, ep)
                
                if (ep + 1) % VALIDATION_INTERVAL == 0: 
                    val_sr = validate_agent(env, agent, VALIDATION_RUNS)
                    writer.add_scalar("validation/success_rate", val_sr, ep)
                    print(f"--- [VALIDATION Ep {ep+1}] Val_SR: {val_sr:.4f} ---")
                    
                    if val_sr > agent.best_success_rate:
                        if best_val_sr_path and os.path.exists(best_val_sr_path): os.remove(best_val_sr_path)
                        new_model_path = os.path.join(models_dir, f"best_VAL_SR_ep{ep+1}.pth")
                        agent.save_checkpoint(new_model_path) 
                        agent.best_success_rate = float(val_sr)
                        best_val_sr_path = new_model_path
                        print(f"  ** New best validation model saved: {val_sr:.4f} **")
                    
                    model_path = os.path.join(models_dir, f"policy_ep{ep+1}.pth") 
                    agent.save_checkpoint(model_path)

        finally: 
            env.close(); writer.close() 
    
    agent.save_checkpoint(os.path.join(models_dir, "policy_2d_final.pth")) 

def test_2d(model_path, test_episodes=20, render=True, run_number=RUN_NUMBER_2D): 
    print(f"--- Starting 2D Test ---") 
    print(f"Using device: {DEVICE}") 
    print(f"Visualization: {'On' if render else 'Off'}") 
    print(f"Loading model from: {model_path}") 
    print(f"Running {test_episodes} episodes.") 

    run_dir, _, _ = setup_run_directory(run_number) 
    test_logs_dir = os.path.join(run_dir, "test_SRA_SAC_2d_NoSDMN") 
    os.makedirs(test_logs_dir, exist_ok=True) 
    
    model_name = os.path.splitext(os.path.basename(model_path))[0] 
    log_file_path = os.path.join(test_logs_dir, f"test_SRA_SAC_2d_NoSDMN_{model_name}.csv") 

    env = Simple2DEnv(render_mode=render) 
    agent = SACAgent(env.state_dim, env.action_dim) 
    
    try: 
        agent.load_checkpoint(model_path) 
    except Exception as e: 
        print(f"Error loading model: {e}") 
        env.close() 
        return 

    csv_header = ["episode", "target_x", "target_y", "energy_sum", "reward_sum", 
                  "avg_reward", "cost_rate", "cost_frequency", "success", "collision", "timeout", 
                  "steps"] 
    
    all_success = []; all_costs = []; all_cost_frequency = []; all_rewards = []; all_steps = [] 
    summary_stats = {}

    with open(log_file_path, "w", newline="") as f: 
        writer_csv = csv.writer(f) 
        writer_csv.writerow(csv_header); f.flush() 

        try: 
            for ep in range(test_episodes): 
                s_raw = env.reset(); s_norm = agent.normalize_state(s_raw)  
                ep_reward = 0.0; ep_cost = 0.0; ep_steps = 0; energy_sum = 0.0; ep_had_cost = False; done = False; info = {} 

                for step in range(MAX_STEPS_2D): 
                    a = agent.select_action(s_norm, evaluate=True) 
                    s2_raw, r, done, info = env.step(a) 
                    s2_norm = agent.normalize_state(s2_raw) 
                    cost_event = info.get("cost_event", 0.0) 
                    if cost_event > 0: ep_had_cost = True
                    ep_reward += r; ep_cost += cost_event; ep_steps += 1; energy_sum += info.get("energy", 0.0) 
                    s_norm = s2_norm 
                    if done: break 
                
                avg_ep_reward = ep_reward / ep_steps 
                avg_ep_cost_rate = ep_cost / ep_steps 
                ep_cost_freq_val = 1.0 if ep_had_cost else 0.0 
                success = int(info.get("arrive", False)); collision = int(info.get("collision", False)); timeout = int(info.get("timeout", False)) 

                all_success.append(success); all_costs.append(avg_ep_cost_rate); all_cost_frequency.append(ep_cost_freq_val) 
                all_rewards.append(ep_reward); all_steps.append(ep_steps) 

                print(f"[Test Ep{ep}] Rwd={ep_reward:.1f}, CostRate={avg_ep_cost_rate:.3f}, CostFreq={ep_cost_freq_val}, Succ={success}, Steps={ep_steps}") 
                
                log_data = [ep, env.target_position[0], env.target_position[1], energy_sum, ep_reward, avg_ep_reward, avg_ep_cost_rate, ep_cost_freq_val, success, collision, timeout, ep_steps] 
                log_data_formatted = [f"{x:.4f}" if isinstance(x, float) else x for x in log_data] 
                writer_csv.writerow(log_data_formatted); f.flush() 

        finally: 
            env.close(); print("--- Test Completed ---") 
            if all_success: 
                avg_sr = np.mean(all_success); avg_cost_rate = np.mean(all_costs); avg_cost_freq = np.mean(all_cost_frequency) 
                avg_reward = np.mean(all_rewards); avg_steps = np.mean(all_steps) 
                summary_stats = { "avg_sr": avg_sr, "avg_cost_rate": avg_cost_rate, "avg_cost_freq": avg_cost_freq, "avg_reward": avg_reward, "avg_steps": avg_steps }
                print(f"Summary over {test_episodes} episodes:") 
                print(f"  Avg Success Rate: {avg_sr:.4f}") 
                print(f"  Avg Cost Rate (Severity):    {avg_cost_rate:.4f}") 
                print(f"  Avg Cost Freq (Reliability): {avg_cost_freq:.4f}") 
                print(f"  Avg Reward Sum:   {avg_reward:.2f}") 
                print(f"  Avg Steps:        {avg_steps:.1f}") 
            print(f"Test log saved to: {log_file_path}") 
            print(f"Test log saved to: {log_file_path}") 

    if summary_stats:
        try:
            with open(log_file_path, "a", newline="") as f:
                writer_csv = csv.writer(f)
                writer_csv.writerow([]); writer_csv.writerow(["---", "Summary Metrics", "---"])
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
    parser = argparse.ArgumentParser(description="Train or Test 2D SRA-SAC NoSDMN") 
    parser.add_argument("--run_number", type=int, default=RUN_NUMBER_2D, help="Run number for logging") 
    parser.add_argument("--render", action="store_true", dest='render', help="Enable Pygame visualization") 
    parser.set_defaults(render=False)
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test"], help="Mode to run: 'train' or 'test'")
    parser.add_argument("--model_path", type=str, default="SRA_SAC_2d_NoSDMN_1/models/best_VAL_SR_ep100.pth") 
    parser.add_argument("--test_episodes", type=int, default=200, help="Number of episodes to run in 'test' mode.")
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
                if part.startswith("SRA_SAC_2d_NoSDMN_"):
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