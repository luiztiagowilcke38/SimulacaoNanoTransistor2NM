import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

# Constantes Físicas (SI)
EPSILON_0 = 8.8541878128e-12
EPSILON_SI = 11.7 * EPSILON_0
EPSILON_HFO2 = 25 * EPSILON_0
Q = 1.60217663e-19

class Eletrostatica:
    """
    Classe para cálculo da eletrostática em dispositivos GAA.
    Resolve a equação de Poisson autoconsistente.
    """
    def __init__(self, L_canal=2e-9, diametro=3e-9, EOT=0.5e-9, dx=0.1e-10):
        self.L = L_canal
        self.diametro = diametro
        self.R = diametro / 2.0
        self.EOT = EOT
        self.dx = dx
        self.N = int(L_canal / dx) + 1
        
        # Comprimento natural para GAA (Escalabilidade)
        # Ref: Auth et al., "Vertical Nanowire Transistors: Electrostatics and Potential for Scaling"
        t_ox = EOT * (EPSILON_HFO2 / (3.9 * EPSILON_0)) # Espessura real do HfO2
        self.lambda_nat = np.sqrt((EPSILON_SI * diametro**2 * np.log(1 + 2*t_ox/diametro) + 3.9*EPSILON_0 * diametro**2 / 8.0) / (2 * 3.9*EPSILON_0))
        
    def resolver_poisson_1d(self, n_elétrons, Vg, Vs, Vd):
        """
        Resolve a equação de Poisson 1D modificada para GAA:
        d2phi/dx2 - (phi - Vg)/lambda^2 = -q * n / epsilon_si
        """
        A = sparse.lil_matrix((self.N, self.N))
        B = np.zeros(self.N)
        
        # Coeficientes da discretização central (d2/dx2)
        coef = 1.0 / (self.dx**2)
        lambda_sq_inv = 1.0 / (self.lambda_nat**2)
        
        for i in range(1, self.N - 1):
            A[i, i-1] = coef
            A[i, i] = -2 * coef - lambda_sq_inv
            A[i, i+1] = coef
            
            # Termo fonte: -q*n/eps - Vg/lambda^2
            B[i] = -Q * n_elétrons[i] / EPSILON_SI - Vg * lambda_sq_inv
            
        # Condições de Contorno (Dirichlet nos contatos)
        A[0, 0] = 1
        B[0] = Vs # Potencial no Source
        
        A[-1, -1] = 1
        B[-1] = Vd # Potencial no Drain
        
        phi = spsolve(A.tocsr(), B)
        return phi

    def calcular_dibl(self, Vth_low, Vth_high, Vd_low, Vd_high):
        """
        DIBL = (Vth_low - Vth_high) / (Vd_high - Vd_low)
        """
        return (Vth_low - Vth_high) / (Vd_high - Vd_low)

    def subthreshold_swing(self, Vg_lista, Id_lista):
        """
        SS = dVg / d(log10(Id))
        """
        log_id = np.log10(Id_lista)
        # Pegar a região linear do log(Id)
        idx = np.where(log_id > -12)[0] # Filtro para evitar ruído de subthreshold profundo
        if len(idx) < 2: return 0.0
        
        dVg = Vg_lista[idx[1]] - Vg_lista[idx[0]]
        dLogId = log_id[idx[1]] - log_id[idx[0]]
        return dVg / dLogId if dLogId != 0 else 0.0
