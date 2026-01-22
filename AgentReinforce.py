#!/usr/bin/env python
# coding: utf-8

# In[2]:


import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as ntw
import torch.optim as optimizer



class AgentofPolicyGradient(ntw.Module):
    def __init__(self,env,gamma):
        self.gamma=gamma
        self.env=env


        self.stateSpace = env.observation_space.shape[0]


        self.actionSpace = self.env.action_space.n

        super (AgentofPolicyGradient, self).__init__()
        self.Layer1 = ntw.Linear(self.stateSpace,128)
        self.Layer2 = ntw.Linear(128,self.actionSpace)
        self.activation_funcn = ntw.Softmax(dim=0)



    def forward(self,clsobj):
        #print('model')
        clsobj = torch.relu(self.Layer1(clsobj))
        clsobj = self.activation_funcn(self.Layer2(clsobj))
        #print(clsobj,'  obj')
        return clsobj



        
    def action_selection(self,state,policy='egreedy'):
        if policy == 'Train':

            action_prob = self(state)
            #print(action_prob,'  in actn selcn pred')

            actn_distbn = torch.distributions.Categorical(action_prob)
            #print('ye hai actn_distbn of torch.distributions.Categorical(action_prob) ', actn_distbn,' khatam \n\n\n')

            action = actn_distbn.sample()
            #print('ye hai action of actn_distbn.sample()', action,' khatam \n\n\n')

            #print('ye hai actn_distbn.log_prob(action)', actn_distbn.log_prob(action), ' khatam \n\n\n')

            entropy = actn_distbn.entropy()

            #print('ye hai action.item()', action.item(),' khatam \n\n\n\n')



            return (action,actn_distbn, entropy)

        elif policy =='Evaluate':
            action_prob = self(state)

            actn_distbn = torch.distributions.Categorical(action_prob)

            action = actn_distbn.sample()
            return action



    def evaluation(self, eval_env, n_eval_episodes=10,max_episode_length =200):
        returns = []  # list to store the reward per episode
        for i in range(n_eval_episodes):
            (s, temporary) = eval_env.reset()
            R_ep = 0
            done = False
            for t in range(max_episode_length):
            #while not done:
                s = torch.from_numpy(s).float()
                a = self.action_selection(s, 'Evaluate')
                (s_prime, r, done, temporary, temporary1) = eval_env.step(a.item())
                R_ep += r
                #s = s_prime
                if done:
                    break
                else:
                    s = s_prime

            returns.append(R_ep)
        mean_return = np.mean(returns)
        print('evaluate ho gaya ache se')
        print(mean_return, ' agent ka mean return')
        return mean_return



        


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




