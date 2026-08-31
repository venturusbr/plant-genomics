import numpy as np
from dataclasses import dataclass
from scipy.integrate import solve_ivp

def generate_Vmat(locs, C6=862690 * 2 * np.pi):
    """
    locs: array-like of shape (nsites, dim)
    """
    locs = np.asarray(locs)
    nsites = locs.shape[0]

    Vmat = np.zeros((nsites, nsites))
    VDel = np.zeros(nsites)

    for i in range(nsites):
        for j in range(nsites):
            if i != j:
                r = np.linalg.norm(locs[i] - locs[j])
                Vmat[i, j] = C6 / r**6
                VDel[i] += Vmat[i, j]

    return Vmat, VDel

def deriv(t, u, params):
    """
    u: state vector (size 3*nsites)
    params: (nsites, Delta, Omega, Vmat, VDel)
    """
    nsites, Delta, Omega, Vmat, VDel = params

    du = np.zeros_like(u)

    # z-components: u[2], u[5], u[8], ...
    sz = u[2::3]
    Bv = Vmat @ sz

    for i in range(nsites):
        Bi = np.array([
            Omega,
            0.0,
            -Delta[i] + Bv[i] / 2 + VDel[i] / 2
        ]) / 2

        s = u[3*i:3*i+3]

        du[3*i]     = Bi[2]*s[1] - Bi[1]*s[2]
        du[3*i + 1] = Bi[0]*s[2] - Bi[2]*s[0]
        du[3*i + 2] = Bi[1]*s[0] - Bi[0]*s[1]

    return du

@dataclass
class ClassicalDetuningLayer:
    atoms: np.ndarray
    Omega: float
    t_start: float
    t_end: float
    step: float
    state: np.ndarray
    readout: str

def apply_classical_layer(layer, x):
    locs = np.asarray(layer.atoms)
    nsites = locs.shape[0]

    Vmat, VDel = generate_Vmat(locs)

    t_eval = np.arange(layer.t_start + layer.step,
                       layer.t_end + 1e-9,
                       layer.step)

    params = (nsites, x, layer.Omega, Vmat, VDel)

    sol = solve_ivp(
        deriv,
        (layer.t_start, layer.t_end),
        layer.state,
        t_eval=t_eval,
        args=(params,),
        method="RK45"
    )

    sol_u = sol.y          # shape (3*nsites, steps)
    sol3 = sol_u[2::3, :]  # z-components

    if layer.readout == "s":
        return sol_u.flatten(order="F")

    elif layer.readout == "z":
        return sol3.flatten(order="F")

    elif layer.readout == "zz":
        steps = sol3.shape[1]
        pairs = []

        for t in range(steps):
            for i in range(nsites):
                for j in range(i+1, nsites):
                    pairs.append(sol3[i, t] * sol3[j, t])

        return np.concatenate([sol3.flatten(order="F"),
                               np.array(pairs)])

    else:
        raise ValueError(f"Unknown readout: {layer.readout}")

def apply_classical_layer_matrix(layer, X):
    """
    X: shape (features, nsamples)
    """
    outs = [apply_classical_layer(layer, X[:, i]) for i in range(X.shape[1])]
    return np.column_stack(outs)

def embedding(x, d0, lbd, encoding_scale):

    embed_list=[]
    for xs in x:
        geometry = [(i * d0 + lbd * xs[i], 0.0) for i in range(len(xs))]

        CRC_parameters=ClassicalDetuningLayer(
            atoms = geometry,
            Omega = 6.283,
            t_start=0.0,
            t_end=4.0,
            step=0.5,
            state=np.tile([0.0, 0.0, -1.0], len(xs)),  # todos no estado |g>
            readout = "zz", #includes both ZZ correlators together with the default Rydberg density as generated embeddings
        )

        X = np.full(shape=(len(xs), 1), fill_value=encoding_scale)
        Y = apply_classical_layer_matrix(CRC_parameters, X)
        embed_list.append(Y)
    
    return np.vstack([a.ravel() for a in embed_list])