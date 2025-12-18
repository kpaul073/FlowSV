import torch
from torch import nn
import torch.nn.functional as F
from models.modules import GradLogPEstimator2d
from models.base import BaseModule
from models.conditional_flow_matching import WookOTConditionalFlowMatcher


def get_noise(t, beta_init, beta_term, cumulative=False):
    if cumulative:
        noise = beta_init*t + 0.5*(beta_term - beta_init)*(t**2)
    else:
        noise = beta_init + (beta_term - beta_init)*t
    return noise

class Denoiser(BaseModule):
    def __init__(
            self,
            feature_channels,
            inference_steps=10,
    ):
        super().__init__()
        self.diffusion_inference_steps = inference_steps
        self.beta_min = 0.05
        self.beta_max = 20
        self.sigma = 0.487
        self.model = GradLogPEstimator2d(16, n_feats = feature_channels)
        self.OTCFM = WookOTConditionalFlowMatcher(sigma = self.sigma)
        self.cfm_loss = nn.MSELoss()
      
    def forward(self, x_hat, ref_x=None, is_inference=False):
        
        
        if is_inference: 
            with torch.no_grad():
                z = x_hat + self.sigma * torch.randn_like(x_hat, device=x_hat.device)
                z0_hat = self.inference(z, x_hat, 5)
            return z0_hat
        else:
            with torch.no_grad():
        
                z = x_hat + self.sigma * torch.randn_like(x_hat, device=x_hat.device)
            z0_hat = self.inference(z, x_hat, 5, n_grad=2)
            cfm_loss = self.calculate_loss(ref_x, x_hat)
            return z0_hat, cfm_loss

    def calculate_loss(self, x0, mu, offset=1e-5):
        # t = torch.rand(x0.shape[0], dtype=x0.dtype, device=x0.device,
        #                requires_grad=False)
        # t = torch.clamp(t, offset, 1.0 - offset)

        # time = t.unsqueeze(-1).unsqueeze(-1)
        # cum_noise = get_noise(time, self.beta_min, self.beta_max, cumulative=True) #
        # mean = x0*torch.exp(-0.5*cum_noise) + mu*(1.0 - torch.exp(-0.5*cum_noise))
        # variance = 1.0 - torch.exp(-cum_noise)
        # z = torch.randn(x0.shape, dtype=x0.dtype, device=x0.device, 
        #                 requires_grad=False)
        # xt = mean + z * torch.sqrt(variance)
        
        # time = t.unsqueeze(-1).unsqueeze(-1)
        # cum_noise = get_noise(time, self.beta_min, self.beta_max, cumulative=True)

        # noise_estimation = self.model(xt, mu, t)

        # noise_estimation *= torch.sqrt(1.0 - torch.exp(-cum_noise))
        # loss = torch.mean((noise_estimation + z)**2)
        t, xt, ut = self.OTCFM.forward(mu, x0)
        vector_field = self.model(xt, mu, t)
        loss = self.cfm_loss(vector_field, ut)
        return loss
    
    def inference(self, z, mu, n_timesteps=5, epsilon=0.0, n_grad=0):
        # timesteps = 1.0 - torch.linspace(1.0, epsilon, n_timesteps)
        # h = (1.0-epsilon) / (n_timesteps-1)

        # xt = z

        # for i in range(n_timesteps-1):
        #     t = timesteps[i] * torch.ones(z.shape[0], dtype=z.dtype, 
        #                                          device=z.device)
        #     vector_field = self.model(xt, mu, t)
        #     xt = xt + h * vector_field

        # vector_field = self.model(xt, mu, timesteps[n_timesteps-1] * torch.ones(z.shape[0], dtype=z.dtype, 
        #                                          device=z.device)) 
        # xt = xt + epsilon * vector_field

        timesteps = 1.0 - torch.linspace(1.0, epsilon, n_timesteps+1)
        h = 1.0 / n_timesteps

        xt = z
        with torch.no_grad():
            for i in range(n_timesteps-n_grad):
                t = timesteps[i] * torch.ones(z.shape[0], dtype=z.dtype, 
                                                    device=z.device)
                vector_field = self.model(xt, mu, t)
                xt = xt + h * vector_field

        for i in range(n_timesteps-n_grad, n_timesteps):
            t = timesteps[i] * torch.ones(z.shape[0], dtype=z.dtype, 
                                                device=z.device)
            vector_field = self.model(xt, mu, t)
            xt = xt + h * vector_field


        return xt
