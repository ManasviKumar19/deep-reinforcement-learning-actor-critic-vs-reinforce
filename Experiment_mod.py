#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pygame


# In[2]:


import numpy as np
import time


# In[3]:


from ActorCriticBootBase import Act_Cri_ntw_learning
from ActorCriticOnlyBoot import Act_Cri_ntw_learning_only_Boot
from ActorCriticWithtBase import Act_Cri_ntw_learning_with_base
from Pol_Grad_Reinforce import PolGra_ntw_learning
# from SARSA import sarsa
# from Nstep import n_step_Q
# from MonteCarlo import monte_carlo
from Helper import LearningCurvePlot, smooth

g = ['act_cri_bot_bas','act_cri_only_boot','act_cri_base','reinforce']
# In[4]:


def average_over_repetitions(backup, n_repetitions, n_episodes, max_episode_length, gamma,n,entropy_reg,learning_rate, policy='egreedy',
                    epsilon=None, temp=None, smoothing_window=None, plot=False,  eval_interval=500):

    returns_over_repetitions = []
    now = time.time()
    
    for rep in range(n_repetitions): # Loop over repetitions
        if backup == 'act_cri_bot_bas':
            returns, timesteps = Act_Cri_ntw_learning(n_episodes, gamma,learning_rate,n,entropy_reg,eval_interval,policy,epsilon,temp,plot,max_episode_length)
            print(returns, ' returns hai')
            print(timesteps)
        elif backup == 'act_cri_only_boot':
            returns, timesteps = Act_Cri_ntw_learning_only_Boot(n_episodes, gamma,learning_rate,n,entropy_reg,eval_interval,policy,epsilon,temp,plot,max_episode_length)
        elif backup == 'act_cri_base':
            returns, timesteps = Act_Cri_ntw_learning_with_base(n_episodes, gamma,learning_rate,n,entropy_reg,eval_interval,policy,epsilon,temp,plot,max_episode_length)
        elif backup == 'reinforce':
            returns, timesteps = PolGra_ntw_learning(n_episodes, gamma,learning_rate, entropy_reg, policy, epsilon, temp, plot,eval_interval)

        returns_over_repetitions.append(returns)
        
    print('Running one setting takes {} minutes'.format((time.time()-now)/60))
    learning_curve = np.mean(np.array(returns_over_repetitions),axis=0) # average over repetitions  
    
    
    if smoothing_window is not None: 
        learning_curve = smooth(learning_curve,smoothing_window) # additional smoothing
        print('smoothing done this time')
    return learning_curve, timesteps  

def experiment():
    ####### Settings
    # Experiment      
    n_repetitions = 1
    smoothing_window = None # Must be an odd number. Use 'None' to switch smoothing off!
    plot = True # Plotting is very slow, switch it off when we run repetitions
    n_episodes = 1000 # Set one extra timestep to ensure evaluation at start and end
    eval_interval = 100
    max_episode_length = 10000
    gamma = 1.0
    epsilon = 1
    temp = 1

    policy = 'Train'

    learning_rate = 0.001
    backup = 'act_cri_bot_bas'
    ns = [200]
    entropy_reg = 0.01
    g = ['act_cri_bot_bas', 'act_cri_only_boot', 'act_cri_base', 'reinforce']

    Plot = LearningCurvePlot(title = 'Abalation Study REINFORCE and ActorCritic Variants')
    Plot.set_ylim(-10000, 0)

    ''' ACTOR CRITIC WITH BOOT AND BASE '''
    backup = 'act_cri_bot_bas'
    for n in ns:
        print(max_episode_length,' is the max_episode_length')
        learning_curve, timesteps = average_over_repetitions(backup, n_repetitions, n_episodes, max_episode_length, 
                                              gamma,n,entropy_reg,learning_rate,policy,epsilon,temp,smoothing_window,plot,eval_interval)
        Plot.add_curve(timesteps,learning_curve,label=r'Actor Critic With Bootstrap and Baseline')
    ''' ACTOR CRITIC ONLY BOOT '''
    backup = 'act_cri_only_boot'
    for n in ns:
        print(max_episode_length,' is the max_episode_length')
        learning_curve, timesteps = average_over_repetitions(backup, n_repetitions, n_episodes, max_episode_length,
                                              gamma,n,entropy_reg,learning_rate,policy,epsilon,temp,smoothing_window,plot,eval_interval)
        Plot.add_curve(timesteps,learning_curve,label=r'Actor Critic With only Bootstrap')

    ''' ACTOR CRITIC WITH ONLY BASE '''
    backup = 'act_cri_base'
    ns = [1]
    for n in ns:
        print(max_episode_length,' is the max_episode_length')
        learning_curve, timesteps = average_over_repetitions(backup, n_repetitions, n_episodes, max_episode_length,
                                              gamma,n,entropy_reg,learning_rate,policy,epsilon,temp,smoothing_window,plot,eval_interval)
        Plot.add_curve(timesteps,learning_curve,label=r'Actor Critic With only BASELINE')

    ''' REINFORCE'''
    backup = 'reinforce'
    for n in ns:
        print(max_episode_length, ' is the max_episode_length')
        learning_curve, timesteps = average_over_repetitions(backup, n_repetitions, n_episodes, max_episode_length,
                                                             gamma, n, entropy_reg, learning_rate, policy, epsilon,
                                                             temp, smoothing_window, plot, eval_interval)
        Plot.add_curve(timesteps, learning_curve, label=r'Policy Gradient REINFORCE')

    # policy = 'softmax'
    # temps = [0.01,0.1,1.0]
    # for temp in temps:
    #     learning_curve, timesteps = average_over_repetitions(backup, n_repetitions, n_episodes, max_episode_length,
    #                                           gamma,n,policy)
    #     Plot.add_curve(timesteps,learning_curve,label=r'softmax, $ \tau $ = {}'.format(temp))
    #Plot.add_hline(optimal_episode_return, label="DP optimum")
    Plot.save('dqnfull.png')
        
 

if __name__ == '__main__':
    experiment()


# In[ ]:





# In[ ]:




