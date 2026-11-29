from __future__ import annotations
import numpy as np
import torch
from scipy import sparse


def edge_operator_coeffs(kind, rows, n, t, L, nu):
    """Coefficients of the boundary operators actually used in the BC loss.

    kind is one of 'dn' (normal slope, clamped), 'Mnn' (bending moment normal
    to the edge) or 'Vn' (effective Kirchhoff shear, free edge).  Keeping the
    coefficients here guarantees that the operator-verification truth and the
    loss use the same discretized operators.
    """
    nx, ny = n[:, 0], n[:, 1]
    tx, ty = t[:, 0], t[:, 1]
    if kind == "dn":
        return {"dx": L * nx, "dy": L * ny}
    if kind == "Mnn":
        return {
            "dxx": L**2 * (nx**2 + nu * tx**2),
            "dxy": L**2 * (2 * nx * ny + 2 * nu * tx * ty),
            "dyy": L**2 * (ny**2 + nu * ty**2),
        }
    if kind == "Vn":
        nnn = {"dxxx": nx**3, "dxxy": 3 * nx**2 * ny, "dxyy": 3 * nx * ny**2, "dyyy": ny**3}
        nss = {
            "dxxx": nx * tx**2,
            "dxxy": 2 * nx * tx * ty + ny * tx**2,
            "dxyy": nx * ty**2 + 2 * ny * tx * ty,
            "dyyy": ny * ty**2,
        }
        return {k: L**3 * (nnn[k] + (2.0 - nu) * nss[k]) for k in nnn}
    raise ValueError(f"Unknown boundary operator kind: {kind}")


def _rows_for_edge(cloud,edge):
    rows=cloud.boundary[edge]
    if cloud.bc[edge]!='free': return rows,cloud.normals[edge],cloud.tangents[edge]
    # At free/non-free transitions the endpoint displacement variation is constrained by the adjacent essential edge.
    # Exclude those endpoint rows from free-edge natural residuals. Free-free corners would need the corner twisting condition.
    remove=set()
    for other,orows in cloud.boundary.items():
        if other!=edge and cloud.bc[other]!='free': remove.update(set(rows).intersection(set(orows)))
    keep=np.array([r not in remove for r in rows])
    return rows[keep],cloud.normals[edge][keep],cloud.tangents[edge][keep]

def _combo_t(q,tops,rows,coeff):
    out=0
    for k,c in coeff.items():
        term=tops.apply(k,q,rows); cc=torch.as_tensor(c,device=q.device,dtype=q.dtype); out=out+cc*term
    return out

def residuals_torch(qr,qi,cloud,tops,plate):
    L=plate.L; nu=plate.nu; out=[]
    for edge in cloud.boundary:
        rows,n,t=_rows_for_edge(cloud,edge)
        if len(rows)==0: continue
        bc=cloud.bc[edge]
        ridx=torch.as_tensor(rows,device=qr.device,dtype=torch.long)
        for q in (qr,qi):
            if bc in ('clamped','simply_supported'): out.append(q[ridx])
            if bc=='clamped': out.append(_combo_t(q,tops,rows,edge_operator_coeffs('dn',rows,n,t,L,nu))); continue
            mcoef=edge_operator_coeffs('Mnn',rows,n,t,L,nu)
            if bc=='simply_supported': out.append(_combo_t(q,tops,rows,mcoef)); continue
            if bc=='free':
                out.append(_combo_t(q,tops,rows,mcoef))
                out.append(_combo_t(q,tops,rows,edge_operator_coeffs('Vn',rows,n,t,L,nu))); continue
            raise ValueError(bc)
    return out


def natural_residuals_torch(qr,qi,cloud,tops,plate):
    """Natural boundary residuals only (Mnn, Vn); essential rows are omitted
    because they are enforced exactly by the null-space projector."""
    L=plate.L; nu=plate.nu; out=[]
    for edge in cloud.boundary:
        rows,n,t=_rows_for_edge(cloud,edge)
        if len(rows)==0: continue
        bc=cloud.bc[edge]
        if bc=='clamped': continue
        mcoef=edge_operator_coeffs('Mnn',rows,n,t,L,nu)
        for q in (qr,qi):
            out.append(_combo_t(q,tops,rows,mcoef))
            if bc=='free':
                out.append(_combo_t(q,tops,rows,edge_operator_coeffs('Vn',rows,n,t,L,nu)))
    return out

def _combo_sparse(bundle,rows,coeff):
    out=None
    for k,c in coeff.items():
        A=bundle.matrix(k,rows); term=sparse.diags(np.asarray(c) if np.ndim(c) else np.full(len(rows),c))@A; out=term if out is None else out+term
    return out.tocsr()

def matrices(cloud,bundle,plate):
    L=plate.L;nu=plate.nu;N=bundle.n;out=[]
    for edge in cloud.boundary:
        rows,n,t=_rows_for_edge(cloud,edge)
        if len(rows)==0:continue
        bc=cloud.bc[edge]
        if bc in ('clamped','simply_supported'):
            I=sparse.csr_matrix((np.ones(len(rows)),(np.arange(len(rows)),rows)),shape=(len(rows),N));out.append((edge+':w',I))
        if bc=='clamped': out.append((edge+':dn',_combo_sparse(bundle,rows,edge_operator_coeffs('dn',rows,n,t,L,nu))));continue
        out.append((edge+':Mnn',_combo_sparse(bundle,rows,edge_operator_coeffs('Mnn',rows,n,t,L,nu))))
        if bc=='free':
            out.append((edge+':Vn',_combo_sparse(bundle,rows,edge_operator_coeffs('Vn',rows,n,t,L,nu))))
    return out


def essential_matrices(cloud,bundle,plate):
    """Sparse rows of the homogeneous essential constraints: w=0 on clamped and
    simply supported edges, and d_n w=0 on clamped edges.  Duplicated w rows at
    corners are dropped; both normal-slope rows of a clamped corner are kept."""
    L=plate.L; nu=plate.nu; N=bundle.n; blocks=[]; seen=set()
    for edge in cloud.boundary:
        rows,n,t=_rows_for_edge(cloud,edge)
        if len(rows)==0: continue
        bc=cloud.bc[edge]
        if bc in ('clamped','simply_supported'):
            keep=[]
            for j,r in enumerate(rows):
                if int(r) not in seen:
                    seen.add(int(r)); keep.append(j)
            if keep:
                kk=np.asarray(keep,int)
                I=sparse.csr_matrix((np.ones(len(kk)),(np.arange(len(kk)),rows[kk])),shape=(len(kk),N))
                blocks.append(I)
        if bc=='clamped':
            blocks.append(_combo_sparse(bundle,rows,edge_operator_coeffs('dn',rows,n,t,L,nu)))
    if not blocks: return None
    return sparse.vstack(blocks).tocsr()


def natural_blocks(cloud,bundle,plate):
    """Named natural BC blocks (Mnn, Vn) used by the consistent direct solver."""
    return [(name,B) for name,B in matrices(cloud,bundle,plate) if not (name.endswith(':w') or name.endswith(':dn'))]


def essential_projector(cloud,bundle,plate):
    """Dense Euclidean projector P = I - C^T (C C^T)^{-1} C onto the null space
    of the essential boundary constraints, i.e. null-space elimination of the
    constrained boundary degrees of freedom."""
    C=essential_matrices(cloud,bundle,plate)
    if C is None or C.shape[0]==0: return None
    Cd=C.toarray()
    CCt=Cd@Cd.T + 1e-24*np.eye(Cd.shape[0])
    X=np.linalg.solve(CCt,Cd)
    return np.eye(bundle.n)-Cd.T@X


class Projector:
    """Exact homogeneous essential-BC elimination: q -> q - C^T(C C^T)^-1 C q.

    The constraint matrix C acts on each output channel separately (q has shape
    (n, nch)), so no dense n x n operator is ever materialized.
    """

    def __init__(self, C):
        C = np.asarray(C, float)
        self.C = torch.as_tensor(C, dtype=torch.float64)
        CCt = C @ C.T + 1e-24 * np.eye(C.shape[0])
        self.inv = torch.as_tensor(np.linalg.inv(CCt), dtype=torch.float64)

    def to(self, device, dtype):
        self.C = self.C.to(device, dtype)
        self.inv = self.inv.to(device, dtype)
        return self

    def apply(self, q):
        x = self.inv @ (self.C @ q)
        return q - self.C.T @ x
