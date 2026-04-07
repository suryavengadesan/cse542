import numpy as np
import matplotlib.pyplot as plt
import math

states = 3 #Number of States
actions = 3 #Number of Actions
rewards = 3 #Number of Rewards per State-action Pair
g = 0.85 #Discount Rate - gamma
v_s = [0, 0, 0] #State-value Function
pi = [0, 0, 0] #Deterministic Policy Function
theta = 1 #Hyperparameter
np.random.seed(0) #Random seed used to initalize Reward Function
R = 100 * np.random.rand(3, 3, 3) #Reward Function: intialize a 3x3x3 tensor of random values from 0 to 100
T = np.full((3,3,3), 1/3) #Transition Function: intialize a 3x3x3 tensor of 1/3s
PI = [] #List to keep track of value function for Policy Iteration
VI = [] #List to keep track of value function for Value Iteration
print(R) #Our specific Reward Function

#Randomly Initialized Reward Function
'''
[[[54.88135039 71.51893664 60.27633761]
  [54.4883183  42.36547993 64.58941131]
  [43.75872113 89.17730008 96.36627605]]
 [[38.34415188 79.17250381 52.88949198]
  [56.80445611 92.55966383  7.10360582]
  [ 8.71292997  2.02183974 83.26198455]]
 [[77.81567509 87.00121482 97.86183422]
  [79.91585642 46.14793623 78.05291763]
  [11.82744259 63.99210213 14.33532874]]]
'''

def policy_iteration(pol, val, thres):
  #Initialize Policy and Value Function
  policy = pol
  threshold = thres
  v_s_init = val
  PI.append(v_s_init.copy())
  #Run first iteration of PE to evaluate your arbitrary policy
  value = policy_evaluation(pi, v_s_init, threshold)
  PI.append(value.copy())
  #Run first iteration of PI to find actions that might prove it
  policy_stable, policy = policy_improvement(pi, value)
  #Repeat PE and PI, until no change in policy improves performance (i.e. policy_stable = True)
  while policy_stable == False:
    value = policy_evaluation(policy, value, threshold)
    PI.append(value.copy())
    policy_stable, policy = policy_improvement(policy, value)
  return policy, value

def policy_evaluation(pol, val, thres):
  policy = pol
  threshold = thres
  v_s_init = val
  delta = math.inf
  #Evalute accuracy until Delta drops below specified threshold value
  while delta >= threshold:
    delta = 0
    #Compute expected return for each state, given the current policy
    for s in range(states):
      v = v_s_init[s]
      E_r = 0
      for s_p in range(states):
        E_r += T[s, policy[s], s_p]*(R[s, policy[s], s_p] + g*v_s_init[s_p])
      v_s_init[s] = E_r
      delta = max(delta, abs(v - v_s_init[s]))
  return v_s_init

def policy_improvement(pol, val):
  policy_stable = True
  policy = pol.copy()
  v_s_init = val
  for s in range(states):
    old_a = pol[s]
    v = v_s_init[s]
    E_r = []
    #Evalute expected value of each state and action pair
    for a in range(actions):
      e_r = 0
      for s_p in range(states):
        e_r += T[s, a, s_p]*(R[s, a, s_p] + g*v_s_init[s_p])
      E_r.append(e_r)
      #Select action the maximizes expected value
      new_a = E_r.index(max(E_r))
      #Compare if action that maximizes expected value is action specified by current policy
      if(old_a != new_a):
        #If not, modify policy and report stability to false, to ensure PI evalutes new policy
        policy[s] = new_a
        policy_stable = False
  return policy_stable, policy
#Run Algorithm
new_pi, new_v = value_iteration(pi, v_s, theta)


def value_iteration(pol, val, thres):
  #Initialize Policy and Value Function
  policy = pol
  threshold = thres
  v_s_init = val
  VI.append(v_s_init.copy())
  delta = math.inf
  #Loop until delta reaches specified threshold
  while delta >= threshold:
    delta = 0
    #Evalute expected value of each state and action pair
    for s in range(states):
      v = v_s_init[s]
      E_r = []
      for a in range(actions):
        e_r = 0
        for s_p in range(states):
          e_r += T[s, a, s_p]*(R[s, a, s_p] + g*v_s_init[s_p])
        E_r.append(e_r)
      #Update policy with action that maximizes return
      policy[s] = E_r.index(max(E_r))
      #Update new state-value function accordingly
      v_s_init[s] = max(E_r)
      delta = max(delta, abs(v - v_s_init[s]))
    I.append(v_s_init.copy())
  return policy, v_s_init
#Run Algorithm
new_pi, new_v = value_iteration(pi, v_s, theta)