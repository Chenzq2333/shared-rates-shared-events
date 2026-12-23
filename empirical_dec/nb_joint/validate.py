"""Independent probability audit using integration over continuous road activity."""
import json
import tempfile
from itertools import product
import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln,expit
from scipy.stats import poisson, nbinom
from fit import HERE,Likelihood,compile_kernel


def gamma_integral(alpha,lam,n,m=0):
    # For one or two independent residual counts conditional on activity,
    # integrate their product against the Gamma law on log(activity).
    k=n+m
    def integrand(u):
        tau=np.exp(u)
        log_kernel=alpha*np.log(alpha)-gammaln(alpha)+(alpha+k)*u-(alpha+sum(lam))*tau
        log_kernel+=n*np.log(lam[0])-gammaln(n+1)
        if len(lam)==2:
            log_kernel+=m*np.log(lam[1])-gammaln(m+1)
        return np.exp(log_kernel)
    return quad(integrand,-220,8,epsabs=1e-14,epsrel=1e-12,limit=220)[0]


def main():
    rows=np.array([(0,0),(0,3),(2,0),(2,1),(1,6),(2,2),(3,7),(8,10)],np.int32)
    z=np.zeros((len(rows),5));z[:,0]=1
    errors=[];grid_errors=[]
    with tempfile.TemporaryDirectory() as td:
        func=compile_kernel(td);kern=Likelihood(func,z,np.ones(len(rows)),rows)
        for alpha,r in [(.30,.6),(.8,1.),(2.5,9.)]:
            b,lc,lv,theta,w=.45,.62,1.15,.43,.04
            q=np.zeros(15);q[[0,5,10,11,12,13]]=np.log([lc,lv,b,alpha,theta,r]);q[14]=np.log(w/(1-w))
            buf=np.empty((len(rows),4));kern.calc(q,"nb_mixture",buf)
            for (c,v),logvals in zip(rows,buf):
                full=sum(poisson.pmf(k,b)*gamma_integral(alpha,[lc,lv],c-k,v-k) for k in range(min(c,v)+1))
                crash=sum(poisson.pmf(k,b)*gamma_integral(alpha,[lc],c-k) for k in range(c+1))
                marks=(c==0 and v==0) if c==0 else nbinom.pmf(v-c,c*r,r/(r+theta))
                marked=crash*marks
                errors.append(abs(np.array([marked,full,(1-w)*marked+w*full])-np.exp(logvals[:3])).max())
            grid=np.array(list(product(range(161),repeat=2)),np.int32)
            zg=np.tile(z[:1],(len(grid),1));g=Likelihood(func,zg,np.ones(len(grid)),grid)
            out=np.empty((len(grid),4));g.calc(q,"nb_mixture",out)
            grid_errors.append(abs(np.exp(out[:,:3]).sum(axis=0)-1).max())
    assert max(errors)<1e-11 and max(grid_errors)<1e-9
    result={"checked_pairs":rows.tolist(),"independent_quadrature_max_abs_mass_error":float(max(errors)),
        "max_normalization_error_on_0_to_160_grid":float(max(grid_errors)),"alpha_r_cases":[[.3,.6],[.8,1.],[2.5,9.]]}
    (HERE/"validation.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__": main()
