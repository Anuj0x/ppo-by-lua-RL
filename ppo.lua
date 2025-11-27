#!/usr/bin/env lua
-- Proximal Policy Optimization (PPO) implementation in Lua using Torch
-- Converted from Python/PyTorch implementation

require 'torch'
require 'nn'
require 'optim'
require 'paths'
require 'math'

-- Set default tensor type to double
torch.setdefaulttensortype('torch.DoubleTensor')

-- Welford's algorithm for online variance estimation
local Welford = {}
function Welford:new()
    local obj = {
        count = 0,
        mean = nil,
        M2 = nil
    }
    setmetatable(obj, self)
    self.__index = self
    return obj
end

function Welford:add(x)
    self.count = self.count + 1
    if self.mean == nil then
        self.mean = x:clone()
        self.M2 = torch.zeros(x:size()):typeAs(x)
    else
        local delta = x - self.mean
        self.mean = self.mean + delta / self.count
        local delta2 = x - self.mean
        self.M2 = self.M2 + delta:cmul(delta2)
    end
end

function Welford:get_mean()
    return self.mean
end

function Welford:get_variance()
    if self.count < 2 then
        return torch.zeros(self.mean:size()):typeAs(self.mean)
    end
    return self.M2 / (self.count - 1)
end

function Welford:get_std()
    return torch.sqrt(self:get_variance())
end

-- Orthogonal initialization
local function init_weights(module, gain)
    if torch.type(module) == 'nn.Linear' then
        local w = module.weight
        local flat_shape = w:numel()
        local a = math.sqrt(2.0 / (w:size(2) + w:size(1)))
        torch.randn(w):mul(a * gain)
        if module.bias then
            module.bias:zero()
        end
    end
end

-- Actor Network
local Pi_FC = torch.class('Pi_FC')

function Pi_FC:__init(obs_size, action_size)
    self.obs_size = obs_size
    self.action_size = action_size

    self.net = nn.Sequential()
    self.net:add(nn.Linear(obs_size, 64))
    self.net:add(nn.Tanh())
    self.net:add(nn.Linear(64, 64))
    self.net:add(nn.Tanh())

    self.mu = nn.Linear(64, action_size)
    self.log_sigma = torch.zeros(action_size) -- Parameter

    -- Initialize weights
    init_weights(self.net:get(1), math.sqrt(2))
    init_weights(self.net:get(3), math.sqrt(2))
    init_weights(self.mu, 0.01)
end

function Pi_FC:forward(x)
    local y = self.net:forward(x)
    local mu = self.mu:forward(y)
    local sigma = torch.exp(self.log_sigma)
    return mu, sigma
end

function Pi_FC:get_parameters()
    local params = {}
    for i = 1, #self.net.modules do
        if torch.type(self.net.modules[i]) == 'nn.Linear' then
            table.insert(params, self.net.modules[i].weight)
            if self.net.modules[i].bias then
                table.insert(params, self.net.modules[i].bias)
            end
        end
    end
    table.insert(params, self.mu.weight)
    if self.mu.bias then
        table.insert(params, self.mu.bias)
    end
    table.insert(params, self.log_sigma)
    return params
end

-- Critic Network
local V_FC = torch.class('V_FC')

function V_FC:__init(obs_size)
    self.obs_size = obs_size

    self.net = nn.Sequential()
    self.net:add(nn.Linear(obs_size, 64))
    self.net:add(nn.Tanh())
    self.net:add(nn.Linear(64, 64))
    self.net:add(nn.Tanh())
    self.net:add(nn.Linear(64, 1))
    self.net:add(nn.View(-1))

    -- Initialize weights
    init_weights(self.net:get(1), math.sqrt(2))
    init_weights(self.net:get(3), math.sqrt(2))
    init_weights(self.net:get(5), 1)
end

function V_FC:forward(x)
    return self.net:forward(x)
end

function V_FC:get_parameters()
    local params = {}
    for i = 1, #self.net.modules do
        if torch.type(self.net.modules[i]) == 'nn.Linear' then
            table.insert(params, self.net.modules[i].weight)
            if self.net.modules[i].bias then
                table.insert(params, self.net.modules[i].bias)
            end
        end
    end
    return params
end

-- Simple Pendulum Environment (simplified simulation)
local PendulumEnv = torch.class('PendulumEnv')

function PendulumEnv:__init()
    self.max_speed = 8
    self.max_torque = 2.0
    self.dt = 0.05
    self.g = 10.0
    self.m = 1.0
    self.l = 1.0
    self.state = nil
end

function PendulumEnv:reset()
    local high = torch.Tensor({math.pi, 1})
    self.state = torch.randn(2):cmul(high)
    return self:_get_obs()
end

function PendulumEnv:_get_obs()
    local theta, thetadot = self.state[1], self.state[2]
    return torch.Tensor({math.cos(theta), math.sin(theta), thetadot})
end

function PendulumEnv:step(action)
    local torque = torch.clamp(action, -self.max_torque, self.max_torque)[1]

    local th, thdot = self.state[1], self.state[2]

    local g = self.g
    local m = self.m
    local l = self.l
    local dt = self.dt

    local newthdot = thdot + (-3*g/(2*l) * math.sin(th + math.pi) + 3/(m*l^2)*torque) * dt
    local newth = th + newthdot*dt

    newthdot = torch.clamp(newthdot, -self.max_speed, self.max_speed)[1]
    self.state = torch.Tensor({newth, newthdot})

    local costs = self.state[1]^2 + 0.1*self.state[2]^2 + 0.001*torque^2

    return self:_get_obs(), -costs, false -- obs, reward, done
end

-- PPO Algorithm
local PPO = torch.class('PPO')

function PPO:__init(args)
    self.args = args

    -- Set random seeds
    torch.manualSeed(self.args.seed)
    math.randomseed(self.args.seed)

    -- Create environment
    self.env = PendulumEnv()

    self.obs_size = 3  -- Pendulum observation size
    self.action_size = 1  -- Pendulum action size

    -- Create networks
    self.actor = Pi_FC(self.obs_size, self.action_size)
    self.critic = V_FC(self.obs_size)

    if self.args.mode == "train" then
        -- Setup training
        self.actor_optim_state = {learningRate = self.args.lr}
        self.critic_optim_state = {learningRate = self.args.lr}

        self.obs_stats = Welford:new()

        -- Create directories
        self.exp_dir = paths.concat("log", "pendulum_swingup", "seed_" .. self.args.seed)
        self.model_dir = paths.concat(self.exp_dir, "models")
        paths.mkdir(self.exp_dir)
        paths.mkdir(self.model_dir)

        self:train()
    elseif self.args.mode == "eval" then
        self:load_checkpoint(self.args.checkpoint)
        self:eval(self.args.episodes, self.args.render)
    end
end

function PPO:normalize_observation(obs, update)
    if update then
        self.obs_stats:add(obs)
    end

    local mean = self.obs_stats:get_mean()
    local std = self.obs_stats:get_std()

    if mean == nil then
        return torch.clamp(obs, -10, 10)
    end

    local normalized = torch.cdiv(obs - mean, torch.clamp(std, 1e-5, math.huge))
    return torch.clamp(normalized, -10, 10)
end

function PPO:train()
    local episode_rewards = {}
    local total_steps = 0

    for episode = 1, self.args.episodes do
        local obs = self.env:reset()
        obs = self:normalize_observation(obs, true)

        local episode_reward = 0
        local episode_obs = {}
        local episode_actions = {}
        local episode_log_probs = {}
        local episode_values = {}
        local episode_rewards_list = {}
        local episode_dones = {}

        local done = false
        local step = 0

        while not done and step < 1000 do  -- Max steps per episode
            -- Get action
            local mu, sigma = self.actor:forward(obs:view(1, -1))
            local dist = torch.distributions.Normal(mu, sigma)
            local action = dist:sample()[1]
            local log_prob = dist:log_prob(action):sum()

            -- Get value
            local value = self.critic:forward(obs:view(1, -1))[1]

            -- Store transition
            table.insert(episode_obs, obs:clone())
            table.insert(episode_actions, action:clone())
            table.insert(episode_log_probs, log_prob)
            table.insert(episode_values, value)

            -- Step environment
            local next_obs, reward, next_done = self.env:step(action)
            next_obs = self:normalize_observation(next_obs, true)

            table.insert(episode_rewards_list, reward)
            table.insert(episode_dones, next_done)

            episode_reward = episode_reward + reward
            obs = next_obs
            done = next_done
            step = step + 1
            total_steps = total_steps + 1
        end

        -- Compute advantages and returns
        local advantages, returns = self:compute_gae(episode_rewards_list, episode_values, episode_dones)

        -- Update policy
        self:update_policy(episode_obs, episode_actions, episode_log_probs, episode_values, advantages, returns)

        -- Logging
        table.insert(episode_rewards, episode_reward)
        if episode % 10 == 0 then
            local avg_reward = 0
            for i = math.max(1, episode-9), episode do
                avg_reward = avg_reward + episode_rewards[i]
            end
            avg_reward = avg_reward / math.min(10, episode)
            print(string.format("Episode %d, Average Reward: %.2f", episode, avg_reward))
        end

        -- Save checkpoint
        if episode % 100 == 0 then
            self:save_checkpoint(paths.concat(self.model_dir, episode .. ".t7"))
        end
    end
end

function PPO:compute_gae(rewards, values, dones)
    local advantages = {}
    local returns = {}

    local gae = 0
    local next_value = 0

    for t = #rewards, 1, -1 do
        local done = dones[t] and 1 or 0
        if t == #rewards then
            next_value = 0
        else
            next_value = values[t+1]
        end

        local delta = rewards[t] + self.args.gamma * next_value * (1 - done) - values[t]
        gae = delta + self.args.gamma * self.args.gae_lambda * (1 - done) * gae

        table.insert(advantages, 1, gae)
        table.insert(returns, 1, gae + values[t])
    end

    return advantages, returns
end

function PPO:update_policy(obs_batch, action_batch, log_prob_batch, value_batch, advantages, returns)
    -- Convert to tensors
    local obs_tensor = torch.cat(obs_batch, 1):t()
    local action_tensor = torch.cat(action_batch)
    local old_log_probs = torch.cat(log_prob_batch)
    local old_values = torch.cat(value_batch)
    local advantages_tensor = torch.Tensor(advantages)
    local returns_tensor = torch.Tensor(returns)

    -- Normalize advantages
    advantages_tensor:add(-advantages_tensor:mean())
    advantages_tensor:div(torch.clamp(advantages_tensor:std(), 1e-5, math.huge))

    local dataset_size = obs_tensor:size(1)

    for epoch = 1, self.args.epochs do
        -- Shuffle data
        local indices = torch.randperm(dataset_size)

        for start_idx = 1, dataset_size, self.args.batch_size do
            local end_idx = math.min(start_idx + self.args.batch_size - 1, dataset_size)
            local batch_indices = indices[{{start_idx, end_idx}}]

            local batch_obs = obs_tensor:index(1, batch_indices)
            local batch_actions = action_tensor:index(1, batch_indices)
            local batch_old_log_probs = old_log_probs:index(1, batch_indices)
            local batch_old_values = old_values:index(1, batch_indices)
            local batch_advantages = advantages_tensor:index(1, batch_indices)
            local batch_returns = returns_tensor:index(1, batch_indices)

            -- Actor update
            local feval_actor = function(x)
                if x ~= self.actor_params then
                    self.actor_params:copy(x)
                end

                self.actor:zeroGradParameters()

                local mu, sigma = self.actor:forward(batch_obs)
                local dist = torch.distributions.Normal(mu, sigma)
                local new_log_probs = dist:log_prob(batch_actions):sum(2)

                local ratio = torch.exp(new_log_probs - batch_old_log_probs)
                local surr1 = ratio:cmul(batch_advantages)
                local surr2 = torch.clamp(ratio, 1-self.args.ppo_clip_term, 1+self.args.ppo_clip_term):cmul(batch_advantages)
                local actor_loss = -torch.min(surr1, surr2):mean()

                local grad_params = self.actor:get_parameters()
                local grads = torch.cat(grad_params)
                actor_loss:backward()

                return actor_loss, grads
            end

            if not self.actor_params then
                self.actor_params = torch.cat(self.actor:get_parameters())
            end

            optim.adam(feval_actor, self.actor_params, self.actor_optim_state)

            -- Critic update
            local feval_critic = function(x)
                if x ~= self.critic_params then
                    self.critic_params:copy(x)
                end

                self.critic:zeroGradParameters()

                local values = self.critic:forward(batch_obs)
                local critic_loss = 0.5 * torch.pow(values - batch_returns, 2):mean()

                local grad_params = self.critic:get_parameters()
                local grads = torch.cat(grad_params)
                critic_loss:backward()

                return critic_loss, grads
            end

            if not self.critic_params then
                self.critic_params = torch.cat(self.critic:get_parameters())
            end

            optim.adam(feval_critic, self.critic_params, self.critic_optim_state)
        end
    end
end

function PPO:eval(episodes, render)
    local total_rewards = 0

    for ep = 1, episodes do
        local obs = self.env:reset()
        obs = self:normalize_observation(obs, false)

        local episode_reward = 0
        local done = false
        local step = 0

        while not done and step < 1000 do
            local mu, sigma = self.actor:forward(obs:view(1, -1))
            local dist = torch.distributions.Normal(mu, sigma)
            local action = dist:sample()[1]

            local next_obs, reward, next_done = self.env:step(action)
            next_obs = self:normalize_observation(next_obs, false)

            episode_reward = episode_reward + reward
            obs = next_obs
            done = next_done
            step = step + 1
        end

        total_rewards = total_rewards + episode_reward
        if render then
            print(string.format("Episode %d reward: %.2f", ep, episode_reward))
        end
    end

    local avg_reward = total_rewards / episodes
    print(string.format("Average evaluation reward: %.2f", avg_reward))
    return avg_reward
end

function PPO:save_checkpoint(filepath)
    local checkpoint = {
        actor_params = self.actor_params,
        critic_params = self.critic_params,
        obs_stats = {
            count = self.obs_stats.count,
            mean = self.obs_stats.mean,
            M2 = self.obs_stats.M2
        }
    }
    torch.save(filepath, checkpoint)
end

function PPO:load_checkpoint(filepath)
    local checkpoint = torch.load(filepath)
    self.actor_params = checkpoint.actor_params
    self.critic_params = checkpoint.critic_params
    self.obs_stats.count = checkpoint.obs_stats.count
    self.obs_stats.mean = checkpoint.obs_stats.mean
    self.obs_stats.M2 = checkpoint.obs_stats.M2
end

-- Command line argument parsing
local function parse_args()
    local args = {}

    -- Default arguments
    args.domain = "pendulum"
    args.task = "swingup"
    args.mode = "train"
    args.episodes = 1000
    args.seed = 0
    args.lr = 2.5e-4
    args.gamma = 0.99
    args.gae_lambda = 0.95
    args.entropy_weightage = 0.0
    args.update_every = 2048
    args.epochs = 10
    args.ppo_clip_term = 0.2
    args.batch_size = 64
    args.render = false
    args.checkpoint = ""

    return args
end

-- Main execution
if arg[1] == "--train" then
    local args = parse_args()
    args.mode = "train"
    args.episodes = tonumber(arg[2]) or 1000
    args.seed = tonumber(arg[3]) or 0
    local ppo = PPO(args)
elseif arg[1] == "--eval" then
    local args = parse_args()
    args.mode = "eval"
    args.episodes = tonumber(arg[2]) or 10
    args.checkpoint = arg[3]
    local ppo = PPO(args)
else
    print("Usage:")
    print("  Train: lua ppo.lua --train [episodes] [seed]")
    print("  Eval:  lua ppo.lua --eval [episodes] [checkpoint]")
end
