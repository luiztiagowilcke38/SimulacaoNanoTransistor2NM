import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

# Constantes Físicas
K_SI = 150.0  # Condutividade térmica do Si (W/m.K)
K_HFO2 = 1.0  # Condutividade térmica do HfO2
Q = 1.60217663e-19

class Termica:
    """
    Módulo para cálculo do gradiente de temperatura e dissipação Joule.
    Resolve a equação de Fourier: -k * d2T/dx2 = Q_dot (Dissipação Joule)
    """
    def __init__(self, L_canal=2e-9, diametro=3e-9, dx=0.1e-10):
        self.L = L_canal
        self.dx = dx
        self.N = int(L_canal / dx) + 1
        self.area = np.pi * (diametro / 2.0)**2
        
    def resolver_equacao_calor(self, Id, Vds, T_ambiente=300):
        """
        Resolve a equação de calor 1D no canal.
        -k * d2T/dx2 = (Id * Vds) / Volume
        """
        k_eff = K_SI
        volume = self.area * self.L
        q_ponto = (Id * Vds) / volume # Densidade de potência dissipada (W/m3)
        
        A = sparse.lil_matrix((self.N, self.N))
        B = np.zeros(self.N)
        
        coef = k_eff / (self.dx**2)
        
        for i in range(1, self.N - 1):
            A[i, i-1] = coef
            A[i, i] = -2 * coef
            A[i, i+1] = coef
            B[i] = -q_ponto
            
        # Condições de contorno: Temperatura fixa nos contatos (Source/Drain)
        A[0, 0] = 1
        B[0] = T_ambiente
        A[-1, -1] = 1
        B[-1] = T_ambiente
        
        T_perfil = spsolve(A.tocsr(), B)
        return T_perfil

    def impacto_termico_vth(self, Vth0, T_atual, T_ref=300):
        """
        Ajusta Vth com base na temperatura.
        Vth(T) = Vth(T0) - alpha * (T - T0)
        """
        alpha = 0.001 # 1mV/K
        return Vth0 - alpha * (T_atual - T_ref)
