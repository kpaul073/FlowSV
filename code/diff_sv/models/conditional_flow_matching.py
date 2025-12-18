# -*- coding: utf-8 -*-
"""
Created on Mon Jun 10 19:51:19 2024

@author: gist
"""
import math
import torch
from typing import Union

# https://github.com/atong01/conditional-flow-matching/blob/main/torchcfm/conditional_flow_matching.py

def pad_t_like_x(t, x):
    """Function to reshape the time vector t by the number of dimensions of x.

    Parameters
    ----------
    x : Tensor, shape (bs, *dim)
        represents the source minibatch
    t : FloatTensor, shape (bs)

    Returns
    -------
    t : Tensor, shape (bs, number of x dimensions)

    Example
    -------
    x: Tensor (bs, C, W, H)
    t: Vector (bs)
    pad_t_like_x(t, x): Tensor (bs, 1, 1, 1)
    """
    if isinstance(t, (float, int)):
        return t
    return t.reshape(-1, *([1] * (x.dim() - 1)))

class ConditionalFlowMatcher:
    def __init__(self, device, sigma: Union[float, int] = 0.0, ):

        self.device = device
        self.sigma = sigma
        
        #elf.alpha = 0.9

    def compute_mu_t(self, x0, x1, t):
        
        t = pad_t_like_x(t, x0)
        return t * x1 + (1 - t) * x0

    def compute_sigma_t(self, t):

        del t
        return self.sigma

    def sample_xt(self, x0, x1, t, epsilon):

        mu_t = self.compute_mu_t(x0, x1, t)
        
        sigma_t = self.compute_sigma_t(t)
        sigma_t = pad_t_like_x(sigma_t, x0)
        
        
        return mu_t + sigma_t * epsilon

    def compute_conditional_flow(self, x0, x1, t, xt):

        del t, xt
        return x1 - x0

    def sample_location_and_conditional_flow(self, x0, x1, t=None, return_noise=False):

        if t is None:
            t = torch.rand(x0.shape[0]).type_as(x0)
            
            #t = self.alpha * t
            
            t = t.to(self.device)
        assert len(t) == x0.shape[0], "t has to have batch size dimension"

        epsilon  = self.sample_noise_like(x0)
        
        xt  = self.sample_xt(x0, x1, t, epsilon )
        
        ut  = self.compute_conditional_flow(x0, x1, t, xt)
        
        if return_noise:
            return t, xt, ut, epsilon 
        else:
            return t, xt, ut
        
    def sample_noise_like(self, x):
        return torch.randn_like(x)
    



class OptimalTransFortConditionalFlowMatcher(ConditionalFlowMatcher):
    
    def compute_mu_t(self, x0, x1, t):
        del x0
        t = pad_t_like_x(t, x1)
        
        return t * x1
    
    def compute_sigma_t(self, t):
        
        return 1 - (1-self.sigma)*t
    
    
    def compute_conditional_flow(self, x0, x1, t, xt):
        del x0
        
        t = pad_t_like_x(t, x1)
        
        return (x1 - (1 - self.sigma) * xt) / (1 - (1 - self.sigma) * t)



class WookOTConditionalFlowMatcher:
    def __init__(self, sigma: Union[float, int] = 0.0, ):

        # self.device = device
        self.sigma = sigma
        
        self.sigma_min = 0
        self.sigma_max = sigma
        
    def compute_mu_t(self, x0, x1, t):
        # del x0
        
        t = pad_t_like_x(t, x1)

        mu_t = t*x1 + (1-t)*x0
        
        return mu_t
    
    def compute_sigma_t(self, t, x0):
        
        t = pad_t_like_x(t, x0)
        
        #sigma_t = 1 - (1 - self.sigma)*t
       
        sigma_t = (1-t)*self.sigma_max + t*self.sigma_min
        
        return sigma_t
    
    
    def forward(self, x0, x1,  t=None):
        
        """
            x0 - noisy signal : [batch, 80, 200]
            x1 - target signal : [batch, 80, 200]
            
        """
        self.device = x0.device
        if t is None:
            t = torch.rand(x0.shape[0]).type_as(x0) # t~U(0,1)
            t = t.to(self.device)
            
        assert len(t) == x0.shape[0], "t has to have batch size dimension"
        
        # add Gussian noise
        z = torch.randn_like(x0)


        mu_t    = self.compute_mu_t(x0, x1, t) # t*x1 + (1-t)*x0
        sigma_t = self.compute_sigma_t(t, x0) # (1 - (1 - self.sigma)*t
        
        
        """
            xt = mu_t + sigma_t * z
            xt = t*x1 + (1-t)*x0 + (self.sigma_max * (1-t) + self.sigma_min * t) * z
                                    
            when time step t == 0
               -> x_0 = x0 + sigma_max*z
               
                 time step t == 1
               -> x_1 = x1 + sigma_min*z
                                    
        """
        
        xt = mu_t + sigma_t * z 
        
        ut = x1 - x0 - (self.sigma_max - self.sigma_min)*z

        return t, xt, ut
        