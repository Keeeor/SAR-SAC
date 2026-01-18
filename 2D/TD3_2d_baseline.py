# 导入通用设置
from common_env_utils import *

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") 

DENSE_PENALTY = 0.5 

# --- TD3 特有超参数 (经过优化以避免冷启动失败) ---
EXPLORATION_NOISE = 0.3  # 增大探索噪声，防止陷入局部最优
POLICY_NOISE = 0.1       # 目标策略平滑噪声
NOISE_CLIP = 0.3         # 噪声截断范围
POLICY_FREQ = 2          # 延迟更新频率 (Critic更新2次，Actor更新1次)
START_STEPS = 20000      # 随机热身步数，保证Buffer多样性

class ReplayBuffer: 
    def __init__(self, capacity): 
        self.buffer = collections.deque(maxlen=capacity) 
        
    def add(self, s, a, r, s2, d): 
        self.buffer.append((s, a, r, s2, d)) 
        
    def sample(self, batch_size): 
        trans = random.sample(self.buffer, batch_size) 
        s, a, r, s2, d = zip(*trans) 
        return (np.array(s), np.array(a), np.array(r).reshape(-1, 1), 
                np.array(s2), np.array(d).reshape(-1, 1))  
                
    def size(self): 
        return len(self.buffer) 

# =================================================================
# TD3 网络结构
# =================================================================

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=HIDDEN_DIM):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, action_dim)
    
    def forward(self, s):
        x = F.relu(self.fc1(s))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return torch.tanh(self.fc4(x)) # 确定性策略，输出 [-1, 1]

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=HIDDEN_DIM):
        super(Critic, self).__init__()
        # Q1 architecture
        self.l1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.l3 = nn.Linear(hidden_dim, hidden_dim)
        self.l4 = nn.Linear(hidden_dim, 1)

        # Q2 architecture
        self.l5 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.l6 = nn.Linear(hidden_dim, hidden_dim)
        self.l7 = nn.Linear(hidden_dim, hidden_dim)
        self.l8 = nn.Linear(hidden_dim, 1)

    def forward(self, s, a):
        sa = torch.cat([s, a], 1)

        q1 = F.relu(self.l1(sa))
        q1 = F.relu(self.l2(q1))
        q1 = F.relu(self.l3(q1))
        q1 = self.l4(q1)

        q2 = F.relu(self.l5(sa))
        q2 = F.relu(self.l6(q2))
        q2 = F.relu(self.l7(q2))
        q2 = self.l8(q2)
        return q1, q2

    def Q1(self, s, a):
        sa = torch.cat([s, a], 1)
        q1 = F.relu(self.l1(sa))
        q1 = F.relu(self.l2(q1))
        q1 = F.relu(self.l3(q1))
        q1 = self.l4(q1)
        return q1

# =================================================================
# TD3 Agent
# =================================================================

class TD3Agent: 
    def __init__(self, state_dim, action_dim, hidden_dim=HIDDEN_DIM): 
        self.action_dim = action_dim 
        self.device = DEVICE 
        
        self.actor = Actor(state_dim, action_dim, hidden_dim).to(self.device)
        self.actor_target = Actor(state_dim, action_dim, hidden_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=LR)

        self.critic = Critic(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic_target = Critic(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=LR)

        self.replay = ReplayBuffer(BUFFER_SIZE) 
        self.total_it = 0
        
        self.best_success_rate = float('-inf') 
        
        # 兼容性设置
        self.policy = self.actor 
        self.state_mean = np.zeros(state_dim, dtype=np.float32)
        self.state_std = np.ones(state_dim, dtype=np.float32)

    def set_norm_stats(self, mean, std):
        self.state_mean = mean
        self.state_std = std

    def normalize_state(self, s):
        return (s - self.state_mean) / self.state_std

    def select_action(self, state, noise_scale=0.1, evaluate=False): 
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        action = self.actor(state_t).cpu().data.numpy().flatten()
        
        if not evaluate:
            # 训练时：添加高斯噪声进行探索
            noise = np.random.normal(0, noise_scale, size=self.action_dim)
            action = (action + noise).clip(-1.0, 1.0)
            
        return action

    def update(self, batch_size=BATCH_SIZE): 
        if self.replay.size() < UPDATE_AFTER: 
            return None
        if self.replay.size() < batch_size: 
            return None
        
        self.total_it += 1

        # 1. 从 Replay Buffer 采样
        s, a, r, s2, done = self.replay.sample(batch_size) 
        state = torch.FloatTensor(s).to(self.device) 
        action = torch.FloatTensor(a).to(self.device) 
        reward = torch.FloatTensor(r).to(self.device) 
        next_state = torch.FloatTensor(s2).to(self.device) 
        not_done = torch.FloatTensor(1 - done).to(self.device) 

        with torch.no_grad():
            # Target Policy Smoothing: 给目标动作加截断噪声
            noise = (torch.randn_like(action) * POLICY_NOISE).clamp(-NOISE_CLIP, NOISE_CLIP)
            next_action = (self.actor_target(next_state) + noise).clamp(-1.0, 1.0)

            # 计算 Target Q
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + (not_done * GAMMA * target_Q)

        # 2. 更新 Critic
        current_Q1, current_Q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        # 加上梯度裁剪，防止初期Loss过大
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=10.0)
        self.critic_optimizer.step()

        # 3. 延迟更新 Actor
        if self.total_it % POLICY_FREQ == 0:
            actor_loss = -self.critic.Q1(state, self.actor(state)).mean()
            
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=10.0)
            self.actor_optimizer.step()

            # 软更新目标网络
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(TAU * param.data + (1 - TAU) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(TAU * param.data + (1 - TAU) * target_param.data)
            
            return float(critic_loss)
            
        return float(critic_loss)
    
    def save_checkpoint(self, path): 
        checkpoint = {
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'state_mean': self.state_mean,
            'state_std': self.state_std
        }
        torch.save(checkpoint, path) 

    def load_checkpoint(self, path): 
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.state_mean = checkpoint['state_mean']
        self.state_std = checkpoint['state_std']
        print(f"TD3 Model loaded from checkpoint.")

# =================================================================
# 环境 (Simple2DEnv) - 保持与 Baseline 一致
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

        # 1. 计算指向目标的单位向量
        to_target = self.target_position - self.pos
        dist_to_target = np.linalg.norm(to_target)
        
        # 2. 计算当前速度的模
        vel_norm = np.linalg.norm(self.vel)
        
        # 只有当距离足够远且无人机在动的时候计算，避免除零错误
        if dist_to_target > 0.1 and vel_norm > 0.1:
            # 归一化向量
            to_target_dir = to_target / dist_to_target
            current_vel_dir = self.vel / vel_norm
            
            # 计算余弦相似度 (Cosine Similarity)
            # 值域 [-1, 1]：1表示正对目标，-1表示背对目标
            alignment = np.dot(to_target_dir, current_vel_dir)
            
            # 加上引导奖励 (系数 0.1 比较温和，不会掩盖主奖励)
            # 如果正对目标，每步多拿 0.1；如果背对，每步少拿 0.1
            reward += 0.1 * alignment
        energy_penalty = (linear_speed / MAX_LINEAR_SPEED) * 0.01 +  (abs(yaw_rate) / MAX_YAW_RATE) * 0.01
        reward -= energy_penalty 

        done = False 
        info = {
            "energy": float(energy_penalty),
            "cost_event": 0.0, 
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

# =================================================================
# 训练主循环
# =================================================================
def setup_run_directory(run_number): 
    run_dir = f"TD3_2d_baseline_{run_number}"  
    logs_dir = os.path.join(run_dir, "logs") 
    models_dir = os.path.join(run_dir, "models") 
    os.makedirs(run_dir, exist_ok=True) 
    os.makedirs(logs_dir, exist_ok=True) 
    os.makedirs(models_dir, exist_ok=True) 
    print(f"Created run directory: {run_dir}") 
    return run_dir, logs_dir, models_dir 

def train_2d(render=False, run_number=RUN_NUMBER_2D):  
    print(f"--- TD3 Baseline Training (Optimized) ---")
    print(f"Using device: {DEVICE}") 
    
    run_dir, logs_dir, models_dir = setup_run_directory(run_number) 
    writer = SummaryWriter(os.path.join(logs_dir, 'train_TD3_2d_baseline')) 
    log_file_path = os.path.join(run_dir, "train_TD3_2d_baseline.csv") 
    
    env = Simple2DEnv(render_mode=render) 
    agent = TD3Agent(env.state_dim, env.action_dim) 


    env.DENSE_ZONE_NUMBER = 0  # type: ignore
    env.fixed_obstacles = []

    with open(log_file_path, "w", newline="") as f: 
        writer_csv = csv.writer(f) 
        csv_header = ["episode", "target_x", "target_y", "energy", "dense_penalty", "reward_sum", "avg_reward", 
                      "success", "collision", "timeout", "steps", "cost_rate", "recent_sr", "critic_loss"] 
        writer_csv.writerow(csv_header) 
        f.flush() 

        try: 
            env.compute_normalization_stats() 
            agent.set_norm_stats(env.state_mean, env.state_std) 
            
            success_history = collections.deque(maxlen=100) 
            best_val_sr_path = None
            
            # 全局步数计数器
            total_steps = 0 

            for ep in range(TOTAL_MAX_EPISODES_2D): 
                s_raw = env.reset() 
                s_norm = agent.normalize_state(s_raw) 
                
                ep_reward = 0.0 
                ep_cost = 0.0 
                ep_steps = 0 
                energy_sum = 0.0
                dense_penalty_sum = 0.0
                done = False 
                info = {}  
                ep_critic_loss = 0.0

                for step in range(MAX_STEPS_2D): 
                    total_steps += 1
                    
                    max_total_steps = TOTAL_MAX_EPISODES_2D * MAX_STEPS_2D
                    progress_ratio = total_steps / max_total_steps
                    
                    # 线性衰减公式：从 0.5 降到 0.1
                    current_noise = max(0.1, 0.5 - 0.4 * progress_ratio)

                    if total_steps < START_STEPS:
                        a = np.random.uniform(-1.0, 1.0, size=agent.action_dim)
                    else:
                        a = agent.select_action(s_norm, current_noise) 
                    
                    s2_raw, r, done, info = env.step(a) 
                    s2_norm = agent.normalize_state(s2_raw) 
                    
                    cost_event = info.get("cost_event", 0.0) 
                    if cost_event > 0: 
                        dense_penalty_sum += DENSE_PENALTY 
                    
                    # 如果只是时间到了 (Timeout)，而不是碰撞或到达，
                    # 对于 Critic 来说，这不应该被视为终止状态 (Terminal State)。
                    real_done = False if info.get("timeout") else done
                        
                    agent.replay.add(s_norm, a, r, s2_norm, float(real_done)) 
                    
                    ep_reward += r 
                    ep_cost += cost_event 
                    ep_steps += 1 
                    energy_sum += info.get("energy", 0.0)
                    
                    # 网络更新
                    if total_steps >= UPDATE_AFTER:
                        loss = agent.update(batch_size=BATCH_SIZE) 
                        if loss is not None:
                            ep_critic_loss = loss

                    s_norm = s2_norm 
                    if done: 
                        break 
                
                avg_ep_reward = ep_reward / ep_steps 
                avg_ep_cost_rate = ep_cost / ep_steps 
                success = int(info.get("arrive", False)) 
                collision = int(info.get("collision", False)) 
                timeout = int(info.get("timeout", False)) 

                success_history.append(success) 
                recent_sr = sum(success_history) / len(success_history) 

                mode_str = "Rnd" if total_steps < START_STEPS else "Pol"
                print(f"[TD3 Ep{ep}] Rwd={ep_reward:.1f}, Succ={success}, Steps={ep_steps}, "
                      f"SR={recent_sr:.2f}, Loss={ep_critic_loss:.4f}, Mode={mode_str}") 

                writer.add_scalar("train/reward_sum", ep_reward, ep) 
                writer.add_scalar("train/success", success, ep) 
                writer.add_scalar("train/recent_success_rate", recent_sr, ep)
                writer.add_scalar("train/critic_loss", ep_critic_loss, ep)
                
                log_data = [ep, env.target_position[0], env.target_position[1], 
                            energy_sum, dense_penalty_sum, ep_reward, avg_ep_reward, success, collision, timeout, ep_steps, 
                            avg_ep_cost_rate, recent_sr, ep_critic_loss] 
                writer_csv.writerow([f"{x:.4f}" if isinstance(x, float) else x for x in log_data]) 
                f.flush()  
                
                if (ep + 1) % VALIDATION_INTERVAL == 0:
                    val_sr = validate_agent(env, agent, VALIDATION_RUNS)
                    writer.add_scalar("validation/success_rate", val_sr, ep)
                    print(f"--- [VALIDATION Ep {ep+1}] Val_SR: {val_sr:.4f} ---")
                    
                    if val_sr > agent.best_success_rate:
                        if best_val_sr_path and os.path.exists(best_val_sr_path):
                            os.remove(best_val_sr_path)
                        new_model_path = os.path.join(models_dir, f"best_VAL_SR_ep{ep+1}.pth")
                        agent.save_checkpoint(new_model_path) 
                        agent.best_success_rate = float(val_sr)
                        best_val_sr_path = new_model_path
                        print(f"  ** New best validation model saved: {val_sr:.4f} **")
                    
                    agent.save_checkpoint(os.path.join(models_dir, f"policy_ep{ep+1}.pth"))

        finally: 
            env.close()  
            writer.close()  
            print("Training completed and resources closed.") 
    
    agent.save_checkpoint(os.path.join(models_dir, "policy_2d_final.pth")) 

# =================================================================
# 测试循环
# =================================================================
def test_2d(model_path, test_episodes=20, render=True, run_number=RUN_NUMBER_2D): 
    print(f"--- Starting 2D Test (TD3 Baseline) ---") 
    print(f"Using device: {DEVICE}") 
    print(f"Visualization: {'On' if render else 'Off'}") 
    print(f"Loading model from: {model_path}") 
    print(f"Running {test_episodes} episodes.") 

    run_dir, _, _ = setup_run_directory(run_number) 
    test_logs_dir = os.path.join(run_dir, "test_TD3_2d") 
    os.makedirs(test_logs_dir, exist_ok=True) 
    
    model_name = os.path.splitext(os.path.basename(model_path))[0] 
    log_file_path = os.path.join(test_logs_dir, f"test_TD3_2d_{model_name}.csv") 

    env = Simple2DEnv(render_mode=render) 
    agent = TD3Agent(env.state_dim, env.action_dim) 
    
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
                
                ep_reward = 0.0 
                ep_cost = 0.0 
                ep_steps = 0 
                energy_sum = 0.0 
                ep_had_cost = False 
                done = False 
                info = {} 

                for step in range(MAX_STEPS_2D): 
                    # 测试时 evaluate=True，完全关闭随机噪声
                    a = agent.select_action(s_norm, evaluate=True) 
                    s2_raw, r, done, info = env.step(a) 
                    s2_norm = agent.normalize_state(s2_raw) 
                    
                    cost = info.get("cost_event", 0.0) 
                    if cost > 0: 
                        ep_had_cost = True
                    
                    ep_reward += r 
                    ep_cost += cost 
                    ep_steps += 1 
                    energy_sum += info.get("energy", 0.0) 
                    
                    s_norm = s2_norm 
                    
                    if done: 
                        break 
                
                avg_ep_reward = ep_reward / ep_steps 
                avg_ep_cost_rate = ep_cost / ep_steps 
                ep_cost_freq_val = 1.0 if ep_had_cost else 0.0 
                success = int(info.get("arrive", False)) 
                collision = int(info.get("collision", False)) 
                timeout = int(info.get("timeout", False)) 

                all_success.append(success) 
                all_costs.append(avg_ep_cost_rate) 
                all_cost_frequency.append(ep_cost_freq_val) 
                all_rewards.append(ep_reward) 
                all_steps.append(ep_steps) 

                print(f"[Test Ep{ep}] Rwd={ep_reward:.1f}, CostRate={avg_ep_cost_rate:.3f}, " 
                      f"Succ={success}, Steps={ep_steps}") 
                
                log_data = [ep, env.target_position[0], env.target_position[1], 
                            ep_reward, energy_sum, avg_ep_reward, avg_ep_cost_rate, 
                            ep_cost_freq_val, success, collision, timeout, 
                            ep_steps] 
                log_data_formatted = [f"{x:.4f}" if isinstance(x, float) else x for x in log_data] 
                writer_csv.writerow(log_data_formatted) 
                f.flush() 

        finally: 
            env.close() 
            print("--- Test Completed (TD3 Baseline) ---") 
            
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

# =================================================================
# 主函数
# =================================================================
if __name__ == "__main__": 
    parser = argparse.ArgumentParser(description="Train or Test 2D TD3 Baseline") 

    parser.add_argument("--run_number", type=int, default=RUN_NUMBER_2D,  
                        help="Run number for logging (e.g., TD3_2d_baseline_5)") 
    parser.add_argument("--render", action="store_true", dest='render',
                        help="Disable Pygame visualization") 
    parser.set_defaults(render=False)
    
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test"],
                        help="Mode to run: 'train' or 'test'")
    
    parser.add_argument("--model_path", type=str, default="TD3_2d_baseline_2/models/best_VAL_SR_ep1600.pth",
                        help="Path to the model checkpoint to load for testing") 
    parser.add_argument("--test_episodes", type=int, default=200,
                        help="Number of episodes to run in 'test' mode.")
    
    args = parser.parse_args() 
    
    if args.mode == "train": 
        train_2d(render=args.render, run_number=args.run_number) 
    elif args.mode == "test": 
        if args.model_path is None: 
            print("Error: Must provide --model_path for test mode.") 
            print("Example: --mode test --model_path TD3_2d_baseline_1/models/best_VAL_SR_ep800.pth") 
            sys.exit(1) 
        
        run_number_from_path = args.run_number
        try: 
            parts = args.model_path.split(os.sep)
            for part in parts:
                if part.startswith("TD3_2d_baseline_"):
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