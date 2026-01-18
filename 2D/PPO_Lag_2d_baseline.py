# 1. 导入通用设置 (包含 np, torch, nn, optim, random, os, sys, csv 等)
from common_env_utils import *

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") 

DENSE_PENALTY = 0.5 
TOTAL_MAX_EPISODES_2D = 5000 

# --- PPO-Lag 特有超参数 ---
PPO_UPDATE_TIMESTEP = 2048  
PPO_EPOCHS = 10             
PPO_EPS_CLIP = 0.2          
PPO_K_LR = 3e-4             
PPO_GAMMA = GAMMA           # 使用 common_env_utils 中的 0.95
PPO_GAE_LAMBDA = 0.95       

# 安全约束参数
COST_LIMIT = 0.1            # 设定的 Cost 阈值
LAMBDA_LR = 0.05            # 拉格朗日乘子学习率
INIT_LAMBDA = 1.0           # 初始 Lambda

# =================================================================
# PPO Buffer
# =================================================================
class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.costs = []          
        self.is_terminals = []
        self.values = [] 
        self.cost_values = []    
    
    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.costs[:]
        del self.is_terminals[:]
        del self.values[:]
        del self.cost_values[:]

    def add(self, s, a, logprob, r, c, done, val, cost_val):
        self.states.append(s)
        self.actions.append(a)
        self.logprobs.append(logprob)
        self.rewards.append(r)
        self.costs.append(c)
        self.is_terminals.append(done)
        self.values.append(val)
        self.cost_values.append(cost_val)

# =================================================================
# PPO-Lag Actor-Critic 网络
# =================================================================
class ActorCriticLag(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=HIDDEN_DIM):
        super(ActorCriticLag, self).__init__()
        
        # 1. Actor
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh() 
        )
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        
        # 2. Reward Critic (V_r)
        self.reward_critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # 3. Cost Critic (V_c)
        self.cost_critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
    def act(self, state):
        action_mean = self.actor(state)
        action_logstd = self.log_std.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        dist = torch.distributions.Normal(action_mean, action_std)
        action = dist.sample()
        action_logprob = dist.log_prob(action).sum(dim=-1)
        reward_val = self.reward_critic(state)
        cost_val = self.cost_critic(state)
        return action.detach(), action_logprob.detach(), reward_val.detach(), cost_val.detach()
    
    def evaluate(self, state, action):
        action_mean = self.actor(state)
        action_logstd = self.log_std.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        dist = torch.distributions.Normal(action_mean, action_std)
        action_logprobs = dist.log_prob(action).sum(dim=-1)
        dist_entropy = dist.entropy().sum(dim=-1)
        reward_vals = self.reward_critic(state)
        cost_vals = self.cost_critic(state)
        return action_logprobs, reward_vals, cost_vals, dist_entropy

# =================================================================
# PPO-Lag Agent
# =================================================================
class PPOLagAgent:
    def __init__(self, state_dim, action_dim, hidden_dim=HIDDEN_DIM):
        self.action_dim = action_dim
        self.device = DEVICE
        
        self.policy = ActorCriticLag(state_dim, action_dim, hidden_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=PPO_K_LR)
        
        self.buffer = RolloutBuffer()
        
        # Lagrangian Multiplier
        self.log_lambda = torch.nn.Parameter(torch.tensor(np.log(INIT_LAMBDA), device=self.device), requires_grad=True)
        self.lambda_optimizer = optim.Adam([self.log_lambda], lr=LAMBDA_LR)
        
        self.best_success_rate = float('-inf')
        self.state_mean = np.zeros(state_dim, dtype=np.float32)
        self.state_std = np.ones(state_dim, dtype=np.float32)
        
    def set_norm_stats(self, mean, std):
        self.state_mean = mean
        self.state_std = std

    def normalize_state(self, s):
        return (s - self.state_mean) / self.state_std

    def select_action(self, state, evaluate=False):
        """ 测试用 """
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            if evaluate:
                action = self.policy.actor(state_t)
            else:
                action, _, _, _ = self.policy.act(state_t)
        return action.cpu().numpy().flatten()

    def select_action_train(self, state):
        """ 训练 Rollout 用 """
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action, logprob, r_val, c_val = self.policy.act(state_t)
        return action.cpu().numpy().flatten(), logprob.cpu().item(), r_val.cpu().item(), c_val.cpu().item()

    def update(self, next_reward_val=0, next_cost_val=0):
        # 1. 准备数据
        old_states = torch.FloatTensor(np.array(self.buffer.states)).to(self.device)
        old_actions = torch.FloatTensor(np.array(self.buffer.actions)).to(self.device)
        old_logprobs = torch.FloatTensor(np.array(self.buffer.logprobs)).to(self.device)
        old_reward_values = torch.FloatTensor(np.array(self.buffer.values)).to(self.device)
        old_cost_values = torch.FloatTensor(np.array(self.buffer.cost_values)).to(self.device)
        
        buffer_rewards = self.buffer.rewards
        buffer_costs = self.buffer.costs
        buffer_terminals = self.buffer.is_terminals
        
        # 2. 计算 GAE
        # (A) Reward GAE
        advantages_r = []
        gae_r = 0
        for i in reversed(range(len(buffer_rewards))):
            if i == len(buffer_rewards) - 1:
                next_val = next_reward_val
                mask = 1 - buffer_terminals[i]
            else:
                next_val = self.buffer.values[i+1]
                mask = 1 - buffer_terminals[i]
            
            delta = buffer_rewards[i] + PPO_GAMMA * next_val * mask - self.buffer.values[i]
            gae_r = delta + PPO_GAMMA * PPO_GAE_LAMBDA * mask * gae_r
            advantages_r.insert(0, gae_r)
            
        # (B) Cost GAE
        advantages_c = []
        gae_c = 0
        for i in reversed(range(len(buffer_costs))):
            if i == len(buffer_costs) - 1:
                next_val = next_cost_val
                mask = 1 - buffer_terminals[i]
            else:
                next_val = self.buffer.cost_values[i+1]
                mask = 1 - buffer_terminals[i]
            
            delta = buffer_costs[i] + PPO_GAMMA * next_val * mask - self.buffer.cost_values[i]
            gae_c = delta + PPO_GAMMA * PPO_GAE_LAMBDA * mask * gae_c
            advantages_c.insert(0, gae_c)
            
        adv_r = torch.FloatTensor(advantages_r).to(self.device)
        adv_c = torch.FloatTensor(advantages_c).to(self.device)
        
        target_v_r = adv_r + old_reward_values
        target_v_c = adv_c + old_cost_values
        
        # Normalize Reward Advantage
        adv_r = (adv_r - adv_r.mean()) / (adv_r.std() + 1e-7)
        # Cost Advantage 归一化
        adv_c = (adv_c - adv_c.mean()) / (adv_c.std() + 1e-7) 

        # 3. PPO Update
        cur_lambda = self.log_lambda.exp().item()
        
        for _ in range(PPO_EPOCHS):
            logprobs, r_vals, c_vals, dist_entropy = self.policy.evaluate(old_states, old_actions)
            r_vals = torch.squeeze(r_vals)
            c_vals = torch.squeeze(c_vals)
            
            # Lagrangian Advantage: A_total = A_r - lambda * A_c
            adv_total = adv_r - cur_lambda * adv_c
            
            ratios = torch.exp(logprobs - old_logprobs)
            surr1 = ratios * adv_total
            surr2 = torch.clamp(ratios, 1-PPO_EPS_CLIP, 1+PPO_EPS_CLIP) * adv_total
            
            loss_r_critic = F.mse_loss(r_vals, target_v_r)
            loss_c_critic = F.mse_loss(c_vals, target_v_c)
            
            # Policy Loss with Entropy (0.01)
            loss_policy = -torch.min(surr1, surr2) - 0.01 * dist_entropy.mean()
            loss = loss_policy + 0.5 * loss_r_critic + 0.5 * loss_c_critic
            
            self.optimizer.zero_grad()
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
            self.optimizer.step()
        
        # 4. Update Lambda
        avg_cost = torch.FloatTensor(buffer_costs).mean().to(self.device)
        lambda_loss = -self.log_lambda * (avg_cost - COST_LIMIT).detach()
        
        self.lambda_optimizer.zero_grad()
        lambda_loss.backward()
        self.lambda_optimizer.step()
        
        with torch.no_grad():
            self.log_lambda.clamp_(min=-5.0, max=5.0)

        self.buffer.clear()
        
        return avg_cost.item(), self.log_lambda.exp().item()

    def save_checkpoint(self, path): 
        checkpoint = {
            'policy_state_dict': self.policy.state_dict(),
            'log_lambda': self.log_lambda,
            'state_mean': self.state_mean,
            'state_std': self.state_std
        }
        torch.save(checkpoint, path) 

    def load_checkpoint(self, path): 
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.log_lambda = checkpoint['log_lambda']
        self.state_mean = checkpoint['state_mean']
        self.state_std = checkpoint['state_std']
        print(f"PPO-Lag Model loaded.")

# =================================================================
# 环境 (Simple2DEnv) - Cost 放在 Info 中，回归标准4值接口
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
        
        # --- Cost Calculation ---
        cost = 0.0
        info = {"energy": float(energy_penalty), "cost_event": 0.0, "arrive": False, "collision": False, "timeout": False}
        
        if self.is_in_fixed_obstacle(self.pos) or np.any(np.abs(self.pos) > BOUNDARY): 
            reward -= 15.0  
            done = True 
            info["collision"] = True 
            cost = 1.0 
        elif self.is_in_dense_zone(self.pos): 
            reward -= DENSE_PENALTY 
            info["cost_event"] = 1.0 
            cost = 1.0 
        elif dist < ARRIVE_DISTANCE_2D: 
            reward += 20.0 
            done = True 
            info["arrive"] = True 
        elif self.step_count >= MAX_STEPS_2D: 
            reward -= 5.0  
            done = True 
            info["timeout"] = True 
            
        self.render()  
        
        # [兼容性关键] 将 cost 放入 info，只返回 4 个值
        info["cost"] = float(cost)
        
        return s2, float(reward), done, info 

# =================================================================
# 训练主循环
# =================================================================
def setup_run_directory(run_number): 
    run_dir = f"PPO_Lag_2d_{run_number}"  
    logs_dir = os.path.join(run_dir, "logs") 
    models_dir = os.path.join(run_dir, "models") 
    os.makedirs(run_dir, exist_ok=True) 
    os.makedirs(logs_dir, exist_ok=True) 
    os.makedirs(models_dir, exist_ok=True) 
    print(f"Created run directory: {run_dir}")
    return run_dir, logs_dir, models_dir 

def train_2d(render=False, run_number=RUN_NUMBER_2D):  
    print(f"--- PPO-Lag Baseline Training ---")
    print(f"Using device: {DEVICE}")
    print(f"Cost Limit: {COST_LIMIT}")
    
    run_dir, logs_dir, models_dir = setup_run_directory(run_number) 
    writer = SummaryWriter(os.path.join(logs_dir, 'train_PPO_Lag_2d')) 
    log_file_path = os.path.join(run_dir, "train_PPO_Lag_2d.csv") 
    
    env = Simple2DEnv(render_mode=render) 
    agent = PPOLagAgent(env.state_dim, env.action_dim) 

    with open(log_file_path, "w", newline="") as f: 
        writer_csv = csv.writer(f) 
        # [同步 SRA-CSAC 日志] 保持前 16 列一致，特有指标放后面
        csv_header = ["episode", "target_x", "target_y", "energy", "dense_penalty", "reward_sum", "avg_reward", 
                      "success", "collision", "timeout", "steps", 
                      "cost_rate", "recent_cost_rate", "cost_frequency", "recent_cost_freq", "recent_sr",
                      "lambda", "avg_cost"] 
        writer_csv.writerow(csv_header) 
        f.flush() 

        try: 
            env.compute_normalization_stats() 
            agent.set_norm_stats(env.state_mean, env.state_std) 
            
            success_history = collections.deque(maxlen=100) 
            cost_history = collections.deque(maxlen=100)           
            cost_frequency_history = collections.deque(maxlen=100) 
            
            best_val_sr_path = None
            time_step = 0 
            
            last_avg_cost = 0.0
            last_lambda = INIT_LAMBDA

            for ep in range(TOTAL_MAX_EPISODES_2D): 
                s_raw = env.reset() 
                s_norm = agent.normalize_state(s_raw) 
                
                ep_reward = 0.0 
                ep_cost_steps = 0.0 
                ep_steps = 0 
                ep_had_cost = False 
                energy_sum = 0.0
                dense_penalty_sum = 0.0
                done = False 
                info = {}  

                for step in range(MAX_STEPS_2D): 
                    time_step += 1
                    
                    a, logprob, r_val, c_val = agent.select_action_train(s_norm)
                    
                    # 标准 4 值解包
                    s2_raw, r, done, info = env.step(a) 
                    
                    # 从 Info 拿 Cost
                    c = info.get("cost", 0.0)
                    
                    s2_norm = agent.normalize_state(s2_raw) 
                    
                    real_done = False if info.get("timeout") else done
                    agent.buffer.add(s_norm, a, logprob, r, c, float(real_done), r_val, c_val)
                    
                    if info.get("cost_event", 0.0) > 0: 
                        dense_penalty_sum += DENSE_PENALTY 
                        ep_had_cost = True 
                    
                    ep_reward += r 
                    ep_cost_steps += info.get("cost_event", 0.0)
                    ep_steps += 1 
                    energy_sum += info.get("energy", 0.0)
                    
                    s_norm = s2_norm 
                    
                    if time_step % PPO_UPDATE_TIMESTEP == 0:
                        with torch.no_grad():
                             _, _, next_r_val, next_c_val = agent.policy.act(torch.FloatTensor(s2_norm).unsqueeze(0).to(DEVICE))
                             next_r_val = next_r_val.cpu().item()
                             next_c_val = next_c_val.cpu().item()
                        
                        last_avg_cost, last_lambda = agent.update(next_reward_val=next_r_val, next_cost_val=next_c_val)
                        
                    if done: 
                        break 
                
                avg_ep_reward = ep_reward / ep_steps 
                avg_ep_cost_rate = ep_cost_steps / ep_steps 
                ep_cost_freq_val = 1.0 if ep_had_cost else 0.0 
                
                success = int(info.get("arrive", False)) 
                collision = int(info.get("collision", False)) 
                timeout = int(info.get("timeout", False)) 

                success_history.append(success) 
                cost_history.append(avg_ep_cost_rate)           
                cost_frequency_history.append(ep_cost_freq_val) 
                
                recent_sr = sum(success_history) / len(success_history) 
                recent_cost_rate = sum(cost_history) / len(cost_history)           
                recent_cost_freq = sum(cost_frequency_history) / len(cost_frequency_history) 

                print(f"[PPO-Lag Ep{ep}] Rwd={ep_reward:.1f}, Succ={success}, C_Rate={avg_ep_cost_rate:.2f}, "
                      f"C_Freq={recent_cost_freq:.2f}, Lam={last_lambda:.2f}, SR={recent_sr:.2f}") 

                writer.add_scalar("train/reward_sum", ep_reward, ep) 
                writer.add_scalar("train/success", success, ep) 
                writer.add_scalar("train/lambda", last_lambda, ep)
                writer.add_scalar("train/cost_rate", avg_ep_cost_rate, ep)
                writer.add_scalar("train/cost_frequency", ep_cost_freq_val, ep) 
                writer.add_scalar("train/recent_cost_rate", recent_cost_rate, ep) 
                writer.add_scalar("train/recent_cost_freq", recent_cost_freq, ep) 
                writer.add_scalar("train/recent_success_rate", recent_sr, ep)
                
                log_data = [ep, env.target_position[0], env.target_position[1], 
                            energy_sum, dense_penalty_sum, ep_reward, avg_ep_reward, success, collision, timeout, ep_steps, 
                            avg_ep_cost_rate, recent_cost_rate, ep_cost_freq_val, recent_cost_freq, recent_sr,
                            last_lambda, last_avg_cost] 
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
                    
                    agent.save_checkpoint(os.path.join(models_dir, f"policy_ep{ep+1}.pth"))

        finally: 
            env.close()  
            writer.close()  
            print("Training completed.") 
    
    agent.save_checkpoint(os.path.join(models_dir, "policy_2d_final.pth")) 

# =================================================================
# 测试循环
# =================================================================
def test_2d(model_path, test_episodes=20, render=True, run_number=RUN_NUMBER_2D): 
    print(f"--- Starting 2D Test (PPO-Lag) ---") 
    print(f"Using device: {DEVICE}") 
    print(f"Visualization: {'On' if render else 'Off'}")
    print(f"Loading model from: {model_path}")

    run_dir, _, _ = setup_run_directory(run_number) 
    test_logs_dir = os.path.join(run_dir, "test_PPO_Lag_2d") 
    os.makedirs(test_logs_dir, exist_ok=True) 
    
    model_name = os.path.splitext(os.path.basename(model_path))[0] 
    log_file_path = os.path.join(test_logs_dir, f"test_PPO_Lag_2d_{model_name}.csv") 

    env = Simple2DEnv(render_mode=render) 
    agent = PPOLagAgent(env.state_dim, env.action_dim) 
    
    try: 
        agent.load_checkpoint(model_path) 
    except Exception as e: 
        print(f"Error loading model: {e}"); 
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
                ep_had_cost = False
                energy_sum = 0.0
                done = False 
                info = {}
                
                for step in range(MAX_STEPS_2D): 
                    a = agent.select_action(s_norm, evaluate=True) 
                    
                    # 4值解包
                    s2_raw, r, done, info = env.step(a) 
                    
                    s2_norm = agent.normalize_state(s2_raw) 
                    
                    cost_event = info.get("cost_event", 0.0)
                    if cost_event > 0:
                        ep_had_cost = True
                        
                    ep_reward += r 
                    ep_cost += cost_event 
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
                
                print(f"[Test Ep{ep}] Rwd={ep_reward:.1f}, C_Rate={avg_ep_cost_rate:.2f}, C_Freq={ep_cost_freq_val}, Succ={success}")
                
                log_data = [ep, env.target_position[0], env.target_position[1], 
                            ep_reward, energy_sum, avg_ep_reward, avg_ep_cost_rate, 
                            ep_cost_freq_val, success, collision, timeout, 
                            ep_steps] 
                writer_csv.writerow([f"{x:.4f}" if isinstance(x, float) else x for x in log_data])
                f.flush()

        finally:
            env.close()
            print("--- Test Completed ---")
            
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
            print(f"Error appending summary: {e}")

# =================================================================
# Main 函数
# =================================================================
if __name__ == "__main__": 
    parser = argparse.ArgumentParser(description="Train or Test 2D PPO-Lag Baseline") 
    
    parser.add_argument("--run_number", type=int, default=RUN_NUMBER_2D,  
                        help="Run number for logging (e.g., PPO_Lag_2d_5)") 
    parser.add_argument("--render", action="store_true", dest='render',
                        help="Disable Pygame visualization") 
    parser.set_defaults(render=False)
    
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test"],
                        help="Mode to run: 'train' or 'test'")
    
    parser.add_argument("--model_path", type=str, default="PPO_Lag_2d_2/models/best_VAL_SR_ep4900.pth",
                        help="Path to the model checkpoint to load for testing") 
    parser.add_argument("--test_episodes", type=int, default=200,
                        help="Number of episodes to run in 'test' mode.")
    
    args = parser.parse_args() 
    
    if args.mode == "train": 
        train_2d(render=args.render, run_number=args.run_number) 
    elif args.mode == "test": 
        if args.model_path is None: 
            print("Error: Must provide --model_path for test mode.") 
            print("Example: --mode test --model_path PPO_Lag_2d_1/models/best_VAL_SR_ep800.pth") 
            sys.exit(1) 
        
        run_number_from_path = args.run_number
        try: 
            parts = args.model_path.split(os.sep)
            for part in parts:
                if part.startswith("PPO_Lag_2d_"):
                    run_number_from_path = int(part.split('_')[-1])
                    if run_number_from_path != args.run_number:
                        print(f"Warning: Inferred run_number {run_number_from_path} from path, overriding.")
                    break
        except Exception:
            pass 
        
        test_2d(model_path=args.model_path, 
                test_episodes=args.test_episodes, 
                render=args.render, 
                run_number=run_number_from_path)