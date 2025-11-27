
A high-performance, lightweight implementation of Proximal Policy Optimization (PPO) in Lua using Torch7.

It delivers efficient reinforcement learning capabilities with minimal dependencies, perfect for continuous control tasks. Built with Lua's speed and Torch7's powerful tensor operations for optimal performance.

## Results
I trained PPO on a few continuous control tasks from [Deepmind Control Suite](https://github.com/deepmind/dm_control/tree/master/dm_control/suite). Results are below.

* Cartpole Swingup : Swing up and balance an unactuated pole by applying forces to a cart at its base.
<p align="center">
<img src="https://adi3e08.github.io/files/blog/ppo/imgs/ppo_cartpole_swingup.png" width="40%"/>
<img src="https://adi3e08.github.io/files/blog/ppo/imgs/ppo_cartpole_swingup.gif" width="31%"/>
</p>

* Reacher Hard : Control a two-link robotic arm to reach a random target location.
<p align="center">
<img src="https://adi3e08.github.io/files/blog/ppo/imgs/ppo_reacher_hard.png" width="40%"/>
<img src="https://adi3e08.github.io/files/blog/ppo/imgs/ppo_reacher_hard.gif" width="31%"/>
</p>

* Pendulum Swingup : Swing up and balance a simple pendulum.
<p align="center">
<img src="https://adi3e08.github.io/files/blog/ppo/imgs/ppo_pendulum_swingup.png" width="40%"/>
<img src="https://adi3e08.github.io/files/blog/ppo/imgs/ppo_pendulum_swingup.gif" width="31%"/>
</p>

## A few implementation details 
When implementing PPO, a few tricks are necessary for good performance across environments. These are not clearly mentioned in the original paper.
* Observation normalization followed by clipping to a range (usually between -10 and 10). This is achieved by maintaining a running mean and variance of observations coming from the simulator. For this purpose we use [Welford's algorithm](https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Welford's_online_algorithm), an efficient and numerically stable algorithm for online variance estimation. We use a Numpy implementation of Welford's algorithm from [here](https://github.com/a-mitani/welford).
* Generalized advantage estimation.
* Normalization of generalized advantage estimates at the batch level.
* Orthogonal initialization of actor, critic networks with appropriate scaling.
* Gradient clipping - ensure that the norm of the concatenated gradients of all parameters does not exceed 0.5.
* Early stopping - calculate approximate KL divergence between the current policy and the old policy, and stop the updates of the current epoch if the approximate KL divergence exceeds some preset threshold.
* Zero weightage given to entropy term in actor loss function.
* Separate actor and critic networks.
* tanh activation functions.

Some other tricks which can be found in other PPO implementations, which we found not necessary are,
* Reward scaling - rewards are divided by the standard deviation of a rolling discounted sum of the rewards, followed by clipping to a range (usually between -10 and 10).
* Value function clipping - the value function loss is clipped in a manner that is similar to the PPO’s clipped surrogate objective.

## Requirements
- Lua 5.1+
- Torch7 (LuaTorch)
- Lua packages: nn, optim, paths

## Installation
First, install Torch7 following the instructions at: https://github.com/torch/distro

Then, install the required Lua packages by running:

    lua install.lua

Or manually install with luarocks:

    luarocks install torch nn optim paths

## Usage
To train PPO on Pendulum Swingup task, run,

    lua ppo.lua --train 2000 0

The data from this experiment will be stored in the folder "./log/pendulum_swingup/seed_0". This folder will contain two sub folders, (i) models : here model checkpoints will be stored.

To evaluate PPO on Pendulum Swingup task, run,

    lua ppo.lua --eval 10 ./log/pendulum_swingup/seed_0/models/1000.t7
  
## References
* John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. [Link](https://arxiv.org/abs/1707.06347).
