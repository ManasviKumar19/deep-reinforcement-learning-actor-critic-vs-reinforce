import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as ntw
import torch.nn.functional as torchfunc
import torch.optim as optimizer
import torch.nn.functional as TorchFunc


class Actor_Critic_ntw(ntw.Module):
    def __init__(self, env, gamma):
        self.gamma = gamma
        self.env = env

        self.stateSpace = env.observation_space.shape[0]

        self.actionSpace = self.env.action_space.n



        super(Actor_Critic_ntw, self).__init__()
        self.Layer1 = ntw.Linear(self.stateSpace, 128)
        self.Layer2 = ntw.Linear(128,64)

        self.Actor = ntw.Linear(64, self.actionSpace)
        self.Critic = ntw.Linear(64, 1)
        print('Actor Critic init done')

    def forward(self, clsobj):
        # print('model')
        clsobj = torchfunc.relu(self.Layer1(clsobj))
        clsobj = torchfunc.relu(self.Layer2(clsobj))
        Actor_obj = self.Actor(clsobj)
        Critic_obj = self.Critic(clsobj)

        # print(clsobj,'  obj')
        return (Actor_obj,Critic_obj)

    def action_selection(self, state, policy='egreedy'):
        if policy == 'Train':

            probabilities, _ = self.forward(state)
            #print(probabilities,' hai')
            action_prob = torchfunc.softmax(probabilities)
            # print(action_prob,'  in actn selcn pred')

            actn_distbn = torch.distributions.Categorical(action_prob)

            action = actn_distbn.sample()
            entropy = actn_distbn.entropy()
            return (action, actn_distbn, entropy)

        elif policy == 'Evaluate':
            probabilities, _ = self.forward(state)

            actn_distbn = torch.distributions.Categorical(probabilities)

            action = actn_distbn.sample()
            return action

    def evaluation(self, eval_env, n_eval_episodes=10, max_episode_length=10):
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
                    s=s_prime

            returns.append(R_ep)
        mean_return = np.mean(returns)
        print('evaluate ho gaya ache se')
        print(mean_return, ' agent ka mean return')
        return mean_return

    def criticNetworkValue(self,states,actions):


        tmp,value = self.forward(states)
        return value




class CriticNetwork(ntw.Module):
    def __init__(self,env,gamma):
        self.gamma = gamma
        self.env = env

        self.stateSpace = env.observation_space.shape[0]

        self.actionSpace = self.env.action_space.n

        super(CriticNetwork, self).__init__()
        self.Layer1 = ntw.Linear(self.stateSpace , 128)
        self.Layer2 = ntw.Linear(128, 64)
        self.Layer3 = ntw.Linear(64,1)
        print('critic ntw done')

    def forward(self, state):

        clsobj = torch.relu(self.Layer1(state))
        clsobj = torch.relu(self.Layer2(clsobj))
        clsobj = self.Layer3(clsobj)

        # print(clsobj,'  obj')
        return clsobj

    def criticNetworkValue(self,states,actions):


        value = self(states)
        return value