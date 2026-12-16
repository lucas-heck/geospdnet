from omegaconf import OmegaConf

OmegaConf.register_new_resolver("len", len, replace=True)
