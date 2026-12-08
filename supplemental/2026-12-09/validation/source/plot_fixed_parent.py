import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from qualification import OUTPUT

base=OUTPUT/"fixed-parent-exhaustive-v1"
rows=json.loads((base/"ablations.json").read_text())["rows"]
methods=["W_gamma_C","W_C","W_gamma","W","gradient","gradient_C","QRE_like"]
labels=[r"$W\gamma/C$",r"$W/C$",r"$W\gamma$",r"$W$","CI gradient","CI gradient / cost","QRE-like score"]
fig,axs=plt.subplots(2,1,figsize=(8,6.8),sharex=True,layout="constrained")
cmap=plt.get_cmap("viridis_r")
norm=Normalize(vmin=0,vmax=90,clip=True)
for ax,case,title in zip(axs,["BeH2_R2.5","H6_R2.2"],[r"BeH$_2$, 2.5 Å",r"H$_6$, 2.2 Å"]):
    stage=sorted([r for r in rows if r["case"]==case],key=lambda r:r["depth"])
    values=np.array([[r["loss_mHa"][m] for r in stage] for m in methods])
    assert np.all(values>=-1.e-8) and values.shape==(7,8)
    im=ax.imshow(values,norm=norm,cmap=cmap,aspect="auto")
    ax.set_yticks(range(7),labels=labels)
    ax.set_xticks(range(8),labels=range(1,9))
    ax.set_title(title,loc="left")
    for i,j in np.ndindex(values.shape):
        val=values[i,j]
        color="white" if val>44 else "#161616"
        ax.text(j,i,f"{val:.1f}",ha="center",va="center",color=color,fontsize=8)
axs[-1].set_xlabel("Depth at which a generator is appended")
fig.colorbar(im,ax=axs,label="Energy above best eligible candidate (mHa)",shrink=.83)
fig.suptitle("One-step candidate selection on two fixed RAACS trajectories")
for ext in ["png","pdf"]:
    fig.savefig(base/("one-step-selection."+ext),dpi=160)
