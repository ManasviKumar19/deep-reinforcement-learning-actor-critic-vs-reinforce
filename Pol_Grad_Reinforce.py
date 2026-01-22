#!/usr/bin/env python
# coding: utf-8

# In[1]:


import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from AgentReinforce import AgentofPolicyGradient
import torch
import torch.nn as ntw
import torch.optim as optimizer


# In[2]:



# In[13]:


class PolicyGradComplete(AgentofPolicyGradient):


    def Ntw_Weight_update(self,optm,rewards,actions,entropies,gamma, entropy_reg):
        optm.zero_grad()
        full_reward = 0
        calculated_rewards = []

        for rew in rewards[::-1]:
            full_reward = rew + (gamma * full_reward)
            calculated_rewards.insert(0,full_reward)
        calculated_rewards = torch.tensor(calculated_rewards)
        calculated_rewards = (calculated_rewards - calculated_rewards.mean()) /calculated_rewards.std()

        grad = torch.tensor(0.0)
        #print(grad, '  init')

        for log_act,rew, entropy in zip(actions,calculated_rewards, entropies):
            #print(grad,' grad')
            #print(log_act,'log_act')
            grad += (-log_act * rew) - (entropy_reg * entropy)

        #print(grad, ' grad hai')

        grad.backward()
        optm.step()

        #calculated_rewards.reverse()


# In[14]:


def PolGra_ntw_learning(episodes, gamma,learning_rate, entropy_reg, policy='egreedy', epsilon=None, temp=None, plot=True,
                        eval_interval = 100,max_episode_length=200):
    env = gym.make("MountainCar-v0", render_mode="rgb_array")
    eval_env = gym.make("MountainCar-v0", render_mode="rgb_array")

    PolGra_agent_obj = PolicyGradComplete(env, gamma)
    model_optimizer = optimizer.Adam(PolGra_agent_obj.parameters(),lr = learning_rate)
    #PolGra_agent_obj.Ntw_Weight_update(entropy_reg)
    eval_timesteps = []
    eval_returns = []
    total_rewards = []



    # MAIN LOOP:
    total_time_step = 0
    for eps in range(episodes):
        (current_state, temporary) = env.reset()

        eps_state_space_list = []
        eps_action_list = []
        eps_reward_list = []
        eps_entropies_list = []

        #per_episode_reward = []
        eps_eval_flag = True
        done = False


        for i in range(max_episode_length):
        #while not done:
            total_time_step +=1
            current_state = torch.from_numpy(current_state).float()
            #print(PolGra_agent_obj(current_state),'  in main pred')

            (action,actn_distbn,entropy) = PolGra_agent_obj.action_selection(current_state, policy)

            (s_next, reward, done, temporary,temporary1) = env.step(action.item())


            eps_state_space_list.append(s_next)
            eps_reward_list.append(reward)
            eps_action_list.append(actn_distbn.log_prob(action))
            eps_entropies_list.append(entropy)

            #current_state = s_next
            # call the training function here self.trainNetwork()
            # Calling the evaluate function
            eval_eps = eps+1
            if (eval_eps % eval_interval) == 0 and (eps_eval_flag == True):
                print(f'going for evaluation for the episode {eps} ')
                eval_return = PolGra_agent_obj.evaluation(eval_env, n_eval_episodes=30,max_episode_length=max_episode_length)
                eval_timesteps.append(total_time_step)
                eval_returns.append(eval_return)
                eps_eval_flag = False

            if done:
               break
            else:
               current_state = s_next

        PolGra_agent_obj.Ntw_Weight_update(model_optimizer,eps_reward_list,eps_action_list,eps_entropies_list, gamma, entropy_reg)

        print(f'sum of rewards for episode{eps} is {np.sum(eps_reward_list)}')
        total_reward = np.sum(eps_reward_list)
        total_rewards.append(total_reward)

        # all_episodes_rewards.append(np.sum(per_episode_reward))
        # print(f'no of timesteps for episode {eps} is {per_episode_timestep} and policy is {policy}')
        # print(f'Total no of timesteps till now is {total_time_step}')
    # print(f'total reward is {np.sum(per_episode_reward)}')
    env.close()

    #print(eval_timesteps)

    #return np.array(eps_reward_list), np.array(list(range(1,episodes+1)))
    return np.array(eval_returns), np.array(eval_timesteps)


# In[ ]:


# In[10]:


def test():
    episodes = 500
    eval_interval = 100
    gamma = 0.95
    learning_rate = 0.01
    entropy_reg = 0.01
    policy = 'Train'
    max_eps_len = 200

    episode_rewards = PolGra_ntw_learning(episodes, gamma, learning_rate,entropy_reg, policy)
    plt.plot(episode_rewards)
    plt.title('Total Reward Over Time')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.show()


if __name__ == '__main__':
    test()

# In[11]:




# In[12]:


# In[ ]:


# In[ ]:


# In[ ]:


# In[ ]:


# In[ ]:
