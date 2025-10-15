# TinyDiffusion
# 
# Visualize Denoiser

from matplotlib import pyplot as plt
import numpy as np
from pathlib import Path
from tqdm import tqdm

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.size"]   = 48

def visualize_denoiser(denoiser, schedule, fpath, xlim=(-10, 10, 128), ylim=(-10, 10, 128)):
    """
    Given a denoiser and a noise schedule, visualize the denoising process.
    """
    # Points over which to calculate denoising
    x, y = np.linspace(*xlim), np.linspace(*ylim)
    xx, yy = np.meshgrid(x, y)
    points = np.stack((xx.flatten(), yy.flatten()))
    
    # Denoising result
    i = 0
    for sigma in tqdm(schedule):
        result = np.asarray([denoiser(p, sigma) for p in points.T])
        phase = np.arctan2(result[:, 0], result[:, 1])
        phase = phase.reshape(len(y), len(x))[::-1]

        # Plot result
        plt.figure(figsize=(32, 32))
        plt.xlabel("Feature 1")
        plt.ylabel("Feature 2")
        plt.imshow(phase, cmap="hsv")
        plt.suptitle(f"Denoising Diffusion Model (Noise Level = {round(sigma, 6):06})")
        plt.savefig(fpath / f"ddim_{i:06}.png")
        plt.close()

        i += 1

if __name__ == "__main__":
    from dataset import Datasaurus
    from denoiser import IdealDenoiser

    # Swiss roll dataset
    # dataset = SwissRoll(np.pi/2, 5*np.pi, 200)
    
    # Datasaurus dataset
    dataset = Datasaurus("datasaurus.csv")
    
    # Construct denoiser
    denoiser = IdealDenoiser(dataset)

    # Construct schedule
    schedule = np.logspace(-2, 1, 240)[::-1]
    
    # Visualize
    visualize_denoiser(denoiser, schedule, Path(f"results"))
