# 导入通用设置
from common_env_utils import *

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") 

DENSE_PENALTY = 0.5 
TOTAL_MAX_EPISODES_2D = 5000 

# --- PPO 特有超参数 ---
PPO_UPDATE_TIMESTEP = 2048  # 每收集多少步数据进行一次更新 (通常为 2048 或 4096)
PPO_EPOCHS = 10             # 每次更新循环多少次
PPO_EPS_CLIP = 0.2          # PPO 截断范围
PPO_K_LR = 3e-4             # 学习率 (通常比 SAC 低) 
PPO_GAE_LAMBDA = 0.95       # GAE 平滑参数

# =================================================================
# PPO Buffer (存储轨迹)
# =================================================================
class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
        self.values = [] # 存储 Critic 的值估计
    
    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]
        del self.values[:]

    def add(self, s, a, logprob, r, done, val):
        self.states.append(s)
        self.actions.append(a)
        self.logprobs.append(logprob)
        self.rewards.append(r)
        self.is_terminals.append(done)
        self.values.append(val)

# =================================================================
# PPO Actor-Critic 网络
# =================================================================
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=HIDDEN_DIM):
        super(ActorCritic, self).__init__()
        
        # Actor (输出 Mean)
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh() # 动作范围归一化到 [-1, 1]
        )
        
        # Log Std (可学习参数，用于连续动作空间的探索)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        
        # Critic (输出 Value)
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self):
        raise NotImplementedError
    
    def act(self, state):
        """ 训练时使用：返回动作、log_prob 和 value """
        action_mean = self.actor(state)
        # 扩展 log_std 以匹配 batch
        action_logstd = self.log_std.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        
        dist = torch.distributions.Normal(action_mean, action_std)
        action = dist.sample()
        
        # 将 action 限制在 [-1, 1] (虽然 actor 输出已经是 tanh，但加了噪声可能会越界，不过 Normal 采样后通常不需要硬截断，这里为了保险)
        # 注意：如果在计算 log_prob 之后再 clip，会导致分布不匹配。
        # PPO 处理连续动作通常直接使用 Gaussian 采样，环境 step 时再 clip。
        
        action_logprob = dist.log_prob(action).sum(dim=-1)
        state_val = self.critic(state)
        
        return action.detach(), action_logprob.detach(), state_val.detach()
    
    def evaluate(self, state, action):
        """ 更新时使用：评估旧动作在新策略下的概率 """
        action_mean = self.actor(state)
        action_logstd = self.log_std.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        
        dist = torch.distributions.Normal(action_mean, action_std)
        
        action_logprobs = dist.log_prob(action).sum(dim=-1)
        dist_entropy = dist.entropy().sum(dim=-1)
        state_values = self.critic(state)
        
        return action_logprobs, state_values, dist_entropy

# =================================================================
# PPO Agent
# =================================================================
class PPOAgent:
    def __init__(self, state_dim, action_dim, hidden_dim=HIDDEN_DIM):
        self.action_dim = action_dim
        self.device = DEVICE
        
        self.policy = ActorCritic(state_dim, action_dim, hidden_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=PPO_K_LR)
        
        self.buffer = RolloutBuffer()
        
        self.best_success_rate = float('-inf')
        self.state_mean = np.zeros(state_dim, dtype=np.float32)
        self.state_std = np.ones(state_dim, dtype=np.float32)
        
    def set_norm_stats(self, mean, std):
        self.state_mean = mean
        self.state_std = std

    def normalize_state(self, s):
        return (s - self.state_mean) / self.state_std

    def select_action(self, state, evaluate=False):
        """ 用于测试和验证 (只返回动作) """
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            if evaluate:
                # 评估时直接取均值 (确定性策略)
                action = self.policy.actor(state_t)
            else:
                action, _, _ = self.policy.act(state_t)
            
        return action.cpu().numpy().flatten()

    def select_action_train(self, state):
        """ 训练 rollout 时使用，返回动作、LogProb 和 Value """
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action, logprob, val = self.policy.act(state_t)
        return action.cpu().numpy().flatten(), logprob.cpu().item(), val.cpu().item()

    def update(self, next_value=0):
        # 将 buffer 转为 tensor
        old_states = torch.FloatTensor(np.array(self.buffer.states)).to(self.device)
        old_actions = torch.FloatTensor(np.array(self.buffer.actions)).to(self.device)
        old_logprobs = torch.FloatTensor(np.array(self.buffer.logprobs)).to(self.device)
        old_values = torch.FloatTensor(np.array(self.buffer.values)).to(self.device)
        
        # 计算 GAE
        advantages = []
        gae = 0
        
        # 这里的 rewards 是 raw rewards
        buffer_rewards = self.buffer.rewards
        buffer_terminals = self.buffer.is_terminals
        
        # 倒序计算
        for i in reversed(range(len(buffer_rewards))):
            if i == len(buffer_rewards) - 1:
                next_val = next_value # 假设最后的 next_state value 为 0 (或者由外部传入，这里简化处理)
                mask = 1 - buffer_terminals[i]
            else:
                next_val = self.buffer.values[i+1]
                mask = 1 - buffer_terminals[i]
            
            delta = buffer_rewards[i] + GAMMA * next_val * mask - self.buffer.values[i]
            gae = delta + GAMMA * PPO_GAE_LAMBDA * mask * gae
            advantages.insert(0, gae)
            
        advantages = torch.FloatTensor(advantages).to(self.device)
        
        # 计算 Target Returns (用于 Critic 更新)
        returns = advantages + old_values

        # Normalize advantages (通常能稳定训练)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-7)

        # 2. Optimize policy for K epochs
        for _ in range(PPO_EPOCHS):
            # Evaluating old actions and values
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            state_values = torch.squeeze(state_values)
            
            # Finding the ratio (pi_theta / pi_theta__old)
            ratios = torch.exp(logprobs - old_logprobs)

            # Finding Surrogate Loss
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1-PPO_EPS_CLIP, 1+PPO_EPS_CLIP) * advantages

            # Final loss = Clip Loss + Value Loss - Entropy Loss
            # Critic loss using MSE between predicted value and target return
            loss = -torch.min(surr1, surr2) + 0.5 * F.mse_loss(state_values, returns) - 0.01 * dist_entropy.mean()
            
            # Take gradient step
            self.optimizer.zero_grad()
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
            self.optimizer.step()
            
        # Clear buffer
        self.buffer.clear()

    def save_checkpoint(self, path): 
        checkpoint = {
            'policy_state_dict': self.policy.state_dict(),
            'state_mean': self.state_mean,
            'state_std': self.state_std
        }
        torch.save(checkpoint, path) 

    def load_checkpoint(self, path): 
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.state_mean = checkpoint['state_mean']
        self.state_std = checkpoint['state_std']
        print(f"PPO Model loaded.")

# =================================================================
# 环境 (Simple2DEnv) - 与 SAC/TD3 完全一致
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
        info = {"energy": float(energy_penalty), "cost_event": 0.0, "arrive": False, "collision": False, "timeout": False}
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
# 训练与测试流程
# =================================================================

def setup_run_directory(run_number): 
    run_dir = f"PPO_2d_{run_number}"  
    logs_dir = os.path.join(run_dir, "logs") 
    models_dir = os.path.join(run_dir, "models") 
    os.makedirs(run_dir, exist_ok=True) 
    os.makedirs(logs_dir, exist_ok=True) 
    os.makedirs(models_dir, exist_ok=True) 
    print(f"Created run directory: {run_dir}")
    return run_dir, logs_dir, models_dir 

def train_2d(render=False, run_number=RUN_NUMBER_2D):  
    print(f"--- PPO Baseline Training ---")
    print(f"Using device: {DEVICE}")
    run_dir, logs_dir, models_dir = setup_run_directory(run_number) 
    writer = SummaryWriter(os.path.join(logs_dir, 'train_PPO_2d_baseline')) 
    log_file_path = os.path.join(run_dir, "train_PPO_2d_baseline.csv") 
    
    env = Simple2DEnv(render_mode=render) 
    agent = PPOAgent(env.state_dim, env.action_dim) 

    with open(log_file_path, "w", newline="") as f: 
        writer_csv = csv.writer(f) 
        csv_header = ["episode", "target_x", "target_y", "energy", "dense_penalty", "reward_sum", "avg_reward", 
                      "success", "collision", "timeout", "steps", "cost_rate", "recent_sr"] 
        writer_csv.writerow(csv_header) 
        f.flush() 

        try: 
            env.compute_normalization_stats() 
            agent.set_norm_stats(env.state_mean, env.state_std) 
            
            success_history = collections.deque(maxlen=100) 
            best_val_sr_path = None
            
            time_step = 0 
            
            print("Starting 2D training...") 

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

                for step in range(MAX_STEPS_2D): 
                    time_step += 1
                    
                    # PPO 收集数据：需要 Action, LogProb, Value
                    a, logprob, val = agent.select_action_train(s_norm)
                    
                    s2_raw, r, done, info = env.step(a) 
                    s2_norm = agent.normalize_state(s2_raw) 
                    
                    # 存入 Buffer
                    real_done = False if info.get("timeout") else done
                    agent.buffer.add(s_norm, a, logprob, r, float(real_done), val)
                    
                    if info.get("cost_event", 0.0) > 0: 
                        dense_penalty_sum += DENSE_PENALTY 
                    
                    ep_reward += r 
                    ep_cost += info.get("cost_event", 0.0)
                    ep_steps += 1 
                    energy_sum += info.get("energy", 0.0)
                    
                    s_norm = s2_norm 
                    
                    # PPO Update (On-Policy，每隔一定步数更新)
                    if time_step % PPO_UPDATE_TIMESTEP == 0:
                        # 计算 next_value：如果当前不是 done，就用网络预测一下下一步的价值
                        with torch.no_grad():
                             _, _, next_val_tensor = agent.policy.act(torch.FloatTensor(s2_norm).unsqueeze(0).to(DEVICE))
                             next_val = next_val_tensor.cpu().item()
                        
                        agent.update(next_value=next_val)
                        
                    if done: 
                        break 
                
                avg_ep_reward = ep_reward / ep_steps 
                avg_ep_cost_rate = ep_cost / ep_steps 
                success = int(info.get("arrive", False)) 
                collision = int(info.get("collision", False)) 
                timeout = int(info.get("timeout", False)) 

                success_history.append(success) 
                recent_sr = sum(success_history) / len(success_history) 

                print(f"[PPO Ep{ep}] Rwd={ep_reward:.1f}, Succ={success}, Steps={ep_steps}, RecentSR={recent_sr:.2f}") 

                writer.add_scalar("train/reward_sum", ep_reward, ep) 
                writer.add_scalar("train/success", success, ep) 
                writer.add_scalar("train/recent_success_rate", recent_sr, ep)
                writer.add_scalar("train/cost_rate", avg_ep_cost_rate, ep)
                
                log_data = [ep, env.target_position[0], env.target_position[1], 
                            energy_sum, dense_penalty_sum, ep_reward, avg_ep_reward, success, collision, timeout, ep_steps, 
                            avg_ep_cost_rate, recent_sr] 
                writer_csv.writerow([f"{x:.4f}" if isinstance(x, float) else x for x in log_data]) 
                f.flush()  
                
                if (ep + 1) % VALIDATION_INTERVAL == 0:
                    val_sr = validate_agent(env, agent, VALIDATION_RUNS)
                    writer.add_scalar("validation/success_rate", val_sr, ep)
                    print(f"--- [VALIDATION Ep {ep+1}] Val_SR: {val_sr:.4f} (from {VALIDATION_RUNS} runs) ---")
                    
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


def test_2d(model_path, test_episodes=20, render=True, run_number=RUN_NUMBER_2D): 
    print(f"--- Starting 2D Test (PPO Baseline) ---") 
    print(f"Using device: {DEVICE}") 
    print(f"Visualization: {'On' if render else 'Off'}") 
    print(f"Loading model from: {model_path}") 
    print(f"Running {test_episodes} episodes.") 

    run_dir, _, _ = setup_run_directory(run_number) 
    test_logs_dir = os.path.join(run_dir, "test_PPO_2d") 
    os.makedirs(test_logs_dir, exist_ok=True) 
    
    model_name = os.path.splitext(os.path.basename(model_path))[0] 
    log_file_path = os.path.join(test_logs_dir, f"test_PPO_2d_{model_name}.csv") 

    env = Simple2DEnv(render_mode=render) 
    agent = PPOAgent(env.state_dim, env.action_dim) 
    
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
                    # PPO 测试时调用 select_action(evaluate=True)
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
            print("--- Test Completed (PPO Baseline) ---") 
            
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
    parser = argparse.ArgumentParser(description="Train or Test 2D PPO Baseline") 

    parser.add_argument("--run_number", type=int, default=RUN_NUMBER_2D,  
                        help="Run number for logging (e.g., PPO_2d_baseline_5)") 
    parser.add_argument("--render", action="store_true", dest='render',
                        help="Disable Pygame visualization") 
    parser.set_defaults(render=False)
    
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test"],
                        help="Mode to run: 'train' or 'test'")
    
    # 测试模式下必须提供的模型路径
    parser.add_argument("--model_path", type=str, default="PPO_2d_2/models/best_VAL_SR_ep4600.pth",
                        help="Path to the model checkpoint to load for testing") 
    parser.add_argument("--test_episodes", type=int, default=200,
                        help="Number of episodes to run in 'test' mode.")
    
    args = parser.parse_args() 
    
    if args.mode == "train": 
        train_2d(render=args.render, run_number=args.run_number) 
    elif args.mode == "test": 
        if args.model_path is None: 
            print("Error: Must provide --model_path for test mode.") 
            print("Example: --mode test --model_path PPO_2d_baseline_1/models/best_VAL_SR_ep800.pth") 
            sys.exit(1) 
        
        run_number_from_path = args.run_number
        try: 
            parts = args.model_path.split(os.sep)
            for part in parts:
                if part.startswith("PPO_2d_baseline_"):
                    run_number_from_path = int(part.split('_')[-1])
                    break
        except Exception:
            pass 
        
        test_2d(model_path=args.model_path, 
                test_episodes=args.test_episodes, 
                render=args.render, 
                run_number=run_number_from_path)