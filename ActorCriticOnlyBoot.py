#!/usr/bin/env python
# coding: utf-8

# In[1]:


import gymnasium as gym
import numpy as np

from AgentActorCritic import Actor_ntw
from AgentActorCritic import CriticNetwork
import torch.nn.functional as TorchFunc
import matplotlib.pyplot as plt
from keras import backend as KB
# In[ ]:

import torch
import torch.nn as ntw
import torch.optim as optimizer


# In[2]:


# In[13]:


class ActorCriticComplete(Actor_ntw, CriticNetwork):
    def __init__(self):
        print('Main class object created')



    def n_step_target_update(self,critic_ntw_obj, actions,states, rewards, n, gamma):
        Q_values = []
        Q_values_final = []
        Q_target = 0
        T_ep = len(states)

        for t in range(T_ep):

            k = min(n,T_ep-t)

            if t + k == T_ep:
                for i in range(k):
                    temp = (gamma ** k) * rewards[i + t]

                    Q_values.append(temp)
                Q_target = sum(Q_values)
                Q_values = []
                Q_values_final.append(Q_target)
            else:
                for i in range(k):
                    temp = (gamma ** k) * rewards[i + t]
                    Q_values.append(temp)
                tmp_state = states[t + k]

                tmp_state = torch.FloatTensor(tmp_state)
                tmp_action = actions[t + k]

                tmp_action = torch.FloatTensor(tmp_action)
                pred_val = critic_ntw_obj.criticNetworkValue(tmp_state,tmp_action)


                Q_target = sum(Q_values) + ((gamma ** n) * pred_val.item())
                Q_values = []
                Q_values_final.append(Q_target)

        # print(Q_values_final)
        # print(type(Q_values_final))
        return np.array([Q_values_final]).reshape([-1,1])

    def Ntw_Weight_update(self,Actor_ntw_optimizer,Critic_ntw_obj,Critic_ntw_optimizer, reward_list, action_list,log_action_list,state_space_list, eps_entropies_list, gamma,
                          entropy_reg,n):
        cs_array = np.array(state_space_list)
        action_array = np.array(action_list)
        rew_array = np.array(reward_list)
        state_value_list = []

        Target_Qvalues = self.n_step_target_update(Critic_ntw_obj,action_array,cs_array,rew_array,n,gamma)

        Target_Qvalues = torch.FloatTensor(Target_Qvalues)

        states_tensor = torch.FloatTensor(cs_array)
        action_tensor = torch.FloatTensor(action_array)
        current_val = Critic_ntw_obj.criticNetworkValue(states_tensor,action_tensor)



        # BASELINE SUBTRACTION
        with torch.no_grad():
            Advantage = Target_Qvalues - current_val


        # Critic Loss
        critic_loss = TorchFunc.mse_loss(Target_Qvalues,current_val)
        #CRITIC DESCENT
        Critic_ntw_optimizer.zero_grad()
        critic_loss.backward()
        Critic_ntw_optimizer.step()

        #Actor Loss
        actor_loss = torch.tensor(0.0)
        for log_act,Tar_Q in zip(log_action_list,Target_Qvalues):
            #print('actor loss using only bootstrap')
            actor_loss += (-log_act * Tar_Q[0])
        Actor_ntw_optimizer.zero_grad()
        actor_loss.backward()
        Actor_ntw_optimizer.step()
        #print('all networks updated')








# In[14]:


def Act_Cri_ntw_learning_only_Boot(episodes, gamma, learning_rate, n, entropy_reg, eval_interval, policy='egreedy', epsilon=None,
                         temp=None, plot=True,
                         max_episode_length=200):
    env = gym.make("MountainCar-v0", render_mode="rgb_array")
    eval_env = gym.make("MountainCar-v0", render_mode="rgb_array")

    test_obj = ActorCriticComplete()
    #print('test obj done')

    Actor_ntw_obj = Actor_ntw(env, gamma)
    Actor_ntw_optimizer = optimizer.Adam(Actor_ntw_obj.parameters(), lr=0.0001)

    Critic_ntw_obj = CriticNetwork(env,gamma)
    Critic_ntw_optimizer = optimizer.Adam(Critic_ntw_obj.parameters(),lr=0.0004)
    eval_timesteps = []
    eval_returns = []
    total_rewards = []

    #MAIN LOOP
    total_time_step = 0
    for eps in range(episodes):
        (current_state, temporary) = env.reset()

        eps_state_space_list = []
        eps_log_of_action_list = []
        eps_action_list = []
        eps_reward_list = []
        eps_entropies_list = []

        eps_eval_flag = True
        done = False
        for i in range(max_episode_length):
        #while not done:
            total_time_step += 1

            current_state = torch.from_numpy(current_state).float()
            #print('curr done')

            (action, actn_distbn, entropy) = Actor_ntw_obj.action_selection(current_state, policy)
            (s_next, reward, done, temporary, temporary1) = env.step(action.item())
            eps_state_space_list.append(s_next)
            eps_reward_list.append(reward)
            eps_log_of_action_list.append(actn_distbn.log_prob(action))
            eps_action_list.append(action.item())
            eps_entropies_list.append(entropy)

            #current_state = s_next

            eval_eps = eps + 1
            if (eval_eps % eval_interval) == 0 and (eps_eval_flag == True):
                print(f'going for evaluation for the episode {eps} ')
                eval_return = Actor_ntw_obj.evaluation(eval_env, n_eval_episodes=30)
                eval_timesteps.append(total_time_step)
                eval_returns.append(eval_return)
                eps_eval_flag = False

            if done:
                break
            else:
                current_state = s_next

        #print('while over')
        test_obj.Ntw_Weight_update(Actor_ntw_optimizer,Critic_ntw_obj,Critic_ntw_optimizer, eps_reward_list, eps_action_list,eps_log_of_action_list,eps_state_space_list, eps_entropies_list, gamma,
                                           entropy_reg,n)


        print(f'sum of rewards for episode{eps} is {np.sum(eps_reward_list)} and the value of n is {n}')
        total_reward = np.sum(eps_reward_list)
        total_rewards.append(total_reward)

    env.close()

    # print(eval_timesteps)

    # return np.array(eps_reward_list), np.array(list(range(1,episodes+1)))
    return np.array(eval_returns), np.array(eval_timesteps)


# In[ ]:


# In[10]:


def test():
    episodes = 2
    n=3
    eval_interval = 200
    gamma = 0.95
    learning_rate = 0.01
    entropy_reg = 0.01
    policy = 'Train'
    max_eps_len = 200

    episode_rewards = Act_Cri_ntw_learning(episodes, gamma, learning_rate,n,eval_interval, entropy_reg, policy, max_eps_len)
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
